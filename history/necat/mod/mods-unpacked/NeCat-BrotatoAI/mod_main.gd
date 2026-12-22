extends Node

const MOD_ID := "NeCat-BrotatoAI"
const LOG_NAME := "NeCat-BrotatoAI:Main"
const PORT := 47201
const SEND_INTERVAL_MENU := 0.25
const SEND_INTERVAL_COMBAT := 0.033  # ~30Hz crisp real-time snapshots (zero frame drop)

var _server: TCP_Server = null
var _client: StreamPeerTCP = null
var _recv_buf := ""
var _send_accum := 0.0

var _ai_enabled := true
var _hud_visible := true
var _hud_layer: CanvasLayer = null
var _hud_label: Label = null
var _hud_text := "NeCat AI: waiting for brain..."

var _move_vec := Vector2.ZERO
var _last_action_active := false

var _cached_main: Node = null
var _cached_shop: Node = null
var _cached_upgrades: Node = null
var _prev_enemy_pos := {}  # instance_id -> Vector2 for velocity estimation
var _prev_proj_pos := {}   # instance_id -> Vector2 for velocity estimation
var _last_tick_time := 0.0


func _init() -> void:
	ModLoaderLog.info("Init", LOG_NAME)


func _ready() -> void:
	ModLoaderLog.info("Ready - starting TCP bridge on 127.0.0.1:%d" % PORT, LOG_NAME)
	set_process(true)
	set_physics_process(true)
	pause_mode = Node.PAUSE_MODE_PROCESS

	_build_hud()
	_start_server()


func _exit_tree() -> void:
	_release_move_actions()
	if _client != null:
		_client.disconnect_from_host()
		_client = null
	if _server != null:
		_server.stop()
		_server = null


func _start_server() -> void:
	_server = TCP_Server.new()
	var err := _server.listen(PORT, "127.0.0.1")
	if err == OK:
		ModLoaderLog.success("TCP bridge listening on 127.0.0.1:%d" % PORT, LOG_NAME)
		_hud_text = "NeCat AI: ready (:%d) | F6 toggle AI | F7 toggle HUD" % PORT
	else:
		ModLoaderLog.error("Failed to listen on port %d (err=%d)" % [PORT, err], LOG_NAME)
		_hud_text = "NeCat AI: port %d error %d" % [PORT, err]
	_update_hud()


func _build_hud() -> void:
	_hud_layer = CanvasLayer.new()
	_hud_layer.layer = 100
	add_child(_hud_layer)

	_hud_label = Label.new()
	_hud_label.rect_position = Vector2(14, 10)
	_hud_label.add_color_override("font_color", Color(0.85, 0.98, 1.0, 0.95))
	_hud_label.add_color_override("font_color_shadow", Color(0.0, 0.0, 0.0, 0.85))
	_hud_label.add_constant_override("shadow_offset_x", 1)
	_hud_label.add_constant_override("shadow_offset_y", 1)
	_hud_label.text = _hud_text
	_hud_layer.add_child(_hud_label)


func _update_hud() -> void:
	if _hud_label != null and is_instance_valid(_hud_label):
		_hud_label.visible = _hud_visible
		var state_tag := "ON" if _ai_enabled else "PAUSED"
		var conn_tag := "LINKED" if (_client != null and _client.get_status() == StreamPeerTCP.STATUS_CONNECTED) else "WAIT"
		_hud_label.text = "[NeCat %s | %s] %s" % [state_tag, conn_tag, _hud_text]


func _unhandled_input(event: InputEvent) -> void:
	if event is InputEventKey and event.pressed and not event.echo:
		if event.scancode == KEY_F6:
			_ai_enabled = not _ai_enabled
			if not _ai_enabled:
				_move_vec = Vector2.ZERO
				_release_move_actions()
			_update_hud()
		elif event.scancode == KEY_F7:
			_hud_visible = not _hud_visible
			_update_hud()


func _process(_delta: float) -> void:
	if _server == null:
		return

	if _server.is_connection_available():
		if _client != null:
			_client.disconnect_from_host()
		_client = _server.take_connection()
		if _client != null:
			_client.set_no_delay(true)
		_recv_buf = ""
		_hud_text = "Brain connected!"
		_update_hud()

	if _client != null:
		var st := _client.get_status()
		if st == StreamPeerTCP.STATUS_CONNECTED:
			_poll_incoming()
		elif st == StreamPeerTCP.STATUS_NONE or st == StreamPeerTCP.STATUS_ERROR:
			_client = null
			_move_vec = Vector2.ZERO
			_release_move_actions()
			_hud_text = "Brain disconnected (waiting...)"
			_update_hud()


func _physics_process(delta: float) -> void:
	var scene := get_tree().current_scene
	if scene == null or not is_instance_valid(scene):
		_release_move_actions()
		return

	var mode := _detect_mode(scene)

	# Keep applying movement every physics frame when in active combat
	if _ai_enabled and mode == "combat" and not get_tree().paused:
		_apply_move_actions(_move_vec)
	else:
		if _last_action_active:
			_release_move_actions()

	_send_accum += delta
	var interval := SEND_INTERVAL_COMBAT if mode == "combat" else SEND_INTERVAL_MENU
	if _client != null and _client.get_status() == StreamPeerTCP.STATUS_CONNECTED and _send_accum >= interval:
		_send_accum = 0.0
		var dt := 0.033
		var now_s := OS.get_ticks_msec() / 1000.0
		if _last_tick_time > 0.0:
			dt = clamp(now_s - _last_tick_time, 0.005, 0.25)
		_last_tick_time = now_s
		var payload := _build_state_snapshot(scene, mode, dt)
		_send_json(payload)


func _detect_mode(scene: Node) -> String:
	var sc := scene.get_script()
	var sp := ""
	if sc != null:
		sp = str(sc.resource_path)
	var nm := scene.name.to_lower()

	if "main.gd" in sp or nm == "main":
		_cached_main = scene
		_cached_shop = null
		var upg = scene.get("_upgrades_ui")
		if upg != null and is_instance_valid(upg) and upg.visible:
			_cached_upgrades = upg
			return "upgrades"
		_cached_upgrades = null
		return "combat"
	elif "shop.gd" in sp or "shop" in nm:
		_cached_shop = scene
		_cached_main = null
		_cached_upgrades = null
		return "shop"
	else:
		_cached_main = null
		_cached_shop = null
		_cached_upgrades = null
		if "title" in nm:
			return "title"
		elif "character" in nm:
			return "character_select"
		elif "weapon" in nm:
			return "weapon_select"
		elif "difficulty" in nm or "danger" in nm:
			return "difficulty_select"
		elif "end_run" in nm or "end" in nm:
			return "end_run"
		return "menu:" + nm


func _poll_incoming() -> void:
	var avail := _client.get_available_bytes()
	if avail <= 0:
		return
	var raw := _client.get_utf8_string(avail)
	if raw == "":
		return
	_recv_buf += raw
	while true:
		var nl := _recv_buf.find("\n")
		if nl < 0:
			break
		var line := _recv_buf.substr(0, nl).strip_edges()
		_recv_buf = _recv_buf.substr(nl + 1)
		if line != "":
			_handle_command(line)


func _handle_command(line: String) -> void:
	var parsed := JSON.parse(line)
	if parsed.error != OK or typeof(parsed.result) != TYPE_DICTIONARY:
		return
	var msg: Dictionary = parsed.result
	var cmd := str(msg.get("cmd", ""))

	match cmd:
		"move":
			var vx := float(msg.get("x", 0.0))
			var vy := float(msg.get("y", 0.0))
			var v := Vector2(vx, vy)
			if v.length() > 1.0:
				v = v.normalized()
			_move_vec = v
		"stop":
			_move_vec = Vector2.ZERO
			_release_move_actions()
		"auto":
			_ai_enabled = bool(msg.get("enabled", true))
			if not _ai_enabled:
				_move_vec = Vector2.ZERO
				_release_move_actions()
			_update_hud()
		"hud":
			_hud_text = str(msg.get("text", ""))
			_update_hud()
		"shop_buy":
			if _ai_enabled:
				_cmd_shop_buy(int(msg.get("index", 0)))
		"shop_lock":
			if _ai_enabled:
				_cmd_shop_lock(int(msg.get("index", 0)))
		"shop_reroll":
			if _ai_enabled:
				_cmd_shop_reroll()
		"shop_go":
			if _ai_enabled:
				_cmd_shop_go()
		"upgrade_choose":
			if _ai_enabled:
				_cmd_upgrade_choose(int(msg.get("index", 0)))
		"upgrade_reroll":
			if _ai_enabled:
				_cmd_upgrade_reroll()
		"crate_take":
			if _ai_enabled:
				_cmd_crate_take()
		"crate_discard":
			if _ai_enabled:
				_cmd_crate_discard()
		"ping":
			_send_json({"type": "pong", "t": OS.get_ticks_msec()})


func _set_action(action_name: String, strength: float) -> void:
	if not InputMap.has_action(action_name):
		return
	if strength > 0.05:
		Input.action_press(action_name, clamp(strength, 0.0, 1.0))
	else:
		if Input.is_action_pressed(action_name):
			Input.action_release(action_name)


func _apply_move_actions(v: Vector2) -> void:
	var rx: float = max(0.0, v.x)
	var lx: float = max(0.0, -v.x)
	var dy: float = max(0.0, v.y)
	var uy: float = max(0.0, -v.y)

	_set_action("analog_move_right", rx)
	_set_action("analog_move_left", lx)
	_set_action("analog_move_down", dy)
	_set_action("analog_move_up", uy)

	_set_action("button_move_right", 1.0 if rx > 0.25 else 0.0)
	_set_action("button_move_left", 1.0 if lx > 0.25 else 0.0)
	_set_action("button_move_down", 1.0 if dy > 0.25 else 0.0)
	_set_action("button_move_up", 1.0 if uy > 0.25 else 0.0)
	_last_action_active = true


func _release_move_actions() -> void:
	for a in [
		"analog_move_right", "analog_move_left", "analog_move_down", "analog_move_up",
		"button_move_right", "button_move_left", "button_move_down", "button_move_up"
	]:
		if InputMap.has_action(a) and Input.is_action_pressed(a):
			Input.action_release(a)
	_last_action_active = false


func _send_json(d: Dictionary) -> void:
	if _client == null or _client.get_status() != StreamPeerTCP.STATUS_CONNECTED:
		return
	var s := JSON.print(d) + "\n"
	var buf := s.to_utf8()
	_client.put_data(buf)


# ============================================================
# STATE EXTRACTION
# ============================================================

func _build_state_snapshot(scene: Node, mode: String, dt: float) -> Dictionary:
	var snap := {
		"type": "state",
		"mode": mode,
		"ai_enabled": _ai_enabled,
		"paused": get_tree().paused,
		"t": OS.get_ticks_msec() / 1000.0,
		"wave": int(_safe_get_run("current_wave", 0)),
		"gold": int(_safe_get_run("gold", 0)),
		"bonus_gold": int(_safe_get_run("bonus_gold", 0)),
		"danger": int(_safe_call_run("get_current_danger", 0)),
	}

	if mode == "combat" or mode == "upgrades":
		_fill_combat_state(scene, snap, dt)
	if mode == "upgrades" and _cached_upgrades != null and is_instance_valid(_cached_upgrades):
		snap["upgrades"] = _extract_upgrades(_cached_upgrades)
	if mode == "shop" and _cached_shop != null and is_instance_valid(_cached_shop):
		snap["shop"] = _extract_shop(_cached_shop)

	return snap


func _safe_get_run(prop: String, default_val):
	var rd = get_node_or_null("/root/RunData")
	if rd == null:
		return default_val
	var v = rd.get(prop)
	if v == null:
		return default_val
	return v


func _safe_call_run(method_name: String, default_val):
	var rd = get_node_or_null("/root/RunData")
	if rd == null or not rd.has_method(method_name):
		return default_val
	return rd.call(method_name)


func _fill_combat_state(main_node: Node, snap: Dictionary, dt: float) -> void:
	# Arena bounds
	var min_x := 0.0
	var min_y := 0.0
	var max_x := 1920.0
	var max_y := 1080.0
	var zs = get_node_or_null("/root/ZoneService")
	if zs != null and zs.has_method("get_current_zone_rect"):
		var rect = zs.call("get_current_zone_rect")
		if typeof(rect) == TYPE_RECT2:
			min_x = rect.position.x
			min_y = rect.position.y
			max_x = rect.position.x + rect.size.x
			max_y = rect.position.y + rect.size.y
	snap["bounds"] = [min_x, min_y, max_x, max_y]

	# Wave timer
	var wt = main_node.get("_wave_timer")
	if wt != null and is_instance_valid(wt):
		snap["time_left"] = float(wt.get("time_left"))
	else:
		snap["time_left"] = 0.0

	# Player state
	var players = main_node.get("_players")
	if typeof(players) == TYPE_ARRAY and players.size() > 0:
		var p = players[0]
		if p != null and is_instance_valid(p):
			var ppos: Vector2 = p.global_position
			var cstats = p.get("current_stats")
			var mstats = p.get("max_stats")
			var hp := 0.0
			var max_hp := 1.0
			var spd := 450.0
			if cstats != null:
				hp = float(cstats.get("health"))
				spd = float(cstats.get("speed"))
			if mstats != null:
				max_hp = max(1.0, float(mstats.get("health")))
			var inv := false
			var inv_t = p.get("_invincibility_timer")
			if inv_t != null and is_instance_valid(inv_t) and inv_t.has_method("is_stopped"):
				inv = not inv_t.is_stopped()
			snap["player"] = {
				"x": snapped(ppos.x, 0.1),
				"y": snapped(ppos.y, 0.1),
				"hp": snapped(hp, 0.1),
				"max_hp": snapped(max_hp, 0.1),
				"speed": snapped(spd, 0.1),
				"invincible": inv,
			}

	# Player stats & weapons summary (for HUD/narration)
	snap["stats"] = _extract_player_stats_summary()

	# Entities from EntitySpawner
	var spawner = main_node.get("_entity_spawner")
	var enemies_out := []
	var bosses_out := []
	var births_out := []
	var neutrals_out := []
	var new_enemy_pos := {}

	if spawner != null and is_instance_valid(spawner):
		var e_arr = spawner.get("enemies")
		if typeof(e_arr) == TYPE_ARRAY:
			for e in e_arr:
				if e != null and is_instance_valid(e):
					var ed := _serialize_enemy(e, dt, new_enemy_pos, false)
					if ed.size() > 0:
						enemies_out.append(ed)
		var b_arr = spawner.get("bosses")
		if typeof(b_arr) == TYPE_ARRAY:
			for b in b_arr:
				if b != null and is_instance_valid(b):
					var bd := _serialize_enemy(b, dt, new_enemy_pos, true)
					if bd.size() > 0:
						bosses_out.append(bd)
		var br_arr = spawner.get("active_births")
		if typeof(br_arr) == TYPE_ARRAY:
			for br in br_arr:
				if br != null and is_instance_valid(br):
					var bp: Vector2 = br.global_position
					births_out.append([snapped(bp.x, 0.1), snapped(bp.y, 0.1)])
		var n_arr = spawner.get("neutrals")
		if typeof(n_arr) == TYPE_ARRAY:
			for n in n_arr:
				if n != null and is_instance_valid(n):
					var np: Vector2 = n.global_position
					neutrals_out.append([snapped(np.x, 0.1), snapped(np.y, 0.1)])

	_prev_enemy_pos = new_enemy_pos
	snap["enemies"] = enemies_out
	snap["bosses"] = bosses_out
	snap["births"] = births_out
	snap["neutrals"] = neutrals_out

	# Enemy projectiles
	var proj_out := []
	var new_proj_pos := {}
	var eprojs = main_node.get("_enemy_projectiles")
	if typeof(eprojs) == TYPE_ARRAY:
		for pr in eprojs:
			if pr != null and is_instance_valid(pr):
				var pid := pr.get_instance_id()
				var pp: Vector2 = pr.global_position
				var vx := 0.0
				var vy := 0.0
				var vel = pr.get("velocity")
				if typeof(vel) == TYPE_VECTOR2:
					vx = vel.x
					vy = vel.y
				elif _prev_proj_pos.has(pid):
					var prev_p: Vector2 = _prev_proj_pos[pid]
					vx = (pp.x - prev_p.x) / dt
					vy = (pp.y - prev_p.y) / dt
				new_proj_pos[pid] = pp
				proj_out.append([snapped(pp.x, 0.1), snapped(pp.y, 0.1), snapped(vx, 0.1), snapped(vy, 0.1)])
	_prev_proj_pos = new_proj_pos
	snap["projectiles"] = proj_out

	# Consumables (fruits = heal, crates = item box!)
	var cons_out := []
	var cons_arr = main_node.get("_consumables")
	if typeof(cons_arr) == TYPE_ARRAY:
		for c in cons_arr:
			if c != null and is_instance_valid(c):
				var cp: Vector2 = c.global_position
				var cdata = c.get("consumable_data")
				var cid := ""
				var is_crate := false
				if cdata != null:
					var my_id = cdata.get("my_id")
					if my_id != null:
						cid = str(my_id)
					is_crate = ("crate" in cid.to_lower()) or ("box" in cid.to_lower())
				cons_out.append([snapped(cp.x, 0.1), snapped(cp.y, 0.1), 1 if is_crate else 0, cid])
	snap["consumables"] = cons_out

	# Gold / Materials (cap to closest 40 for ultra-low JSON overhead)
	var gold_out := []
	var g_arr = main_node.get("_active_golds")
	if typeof(g_arr) == TYPE_ARRAY:
		var count := 0
		for g in g_arr:
			if g != null and is_instance_valid(g) and g.visible:
				var gp: Vector2 = g.global_position
				gold_out.append([snapped(gp.x, 0.1), snapped(gp.y, 0.1), int(g.get("value") if g.get("value") != null else 1)])
				count += 1
				if count >= 45:
					break
	snap["golds"] = gold_out


func _serialize_enemy(e: Node, dt: float, new_map: Dictionary, is_boss: bool) -> Array:
	if not e.has_method("get_global_position") and not ("global_position" in e):
		return []
	var ep: Vector2 = e.global_position
	var eid := e.get_instance_id()
	var vx := 0.0
	var vy := 0.0
	if _prev_enemy_pos.has(eid):
		var prev_e: Vector2 = _prev_enemy_pos[eid]
		vx = (ep.x - prev_e.x) / dt
		vy = (ep.y - prev_e.y) / dt
	new_map[eid] = ep

	var is_loot := 1 if bool(e.get("is_loot")) else 0
	var charmed := 1 if bool(e.get("_is_charmed")) else 0
	var hp := 0.0
	var cstats = e.get("current_stats")
	if cstats != null:
		hp = float(cstats.get("health"))
	var name_id := str(e.get("enemy_id") if e.get("enemy_id") != null else "")
	return [
		snapped(ep.x, 0.1),
		snapped(ep.y, 0.1),
		snapped(vx, 0.1),
		snapped(vy, 0.1),
		1 if is_boss else 0,
		is_loot,
		charmed,
		snapped(hp, 0.1),
		name_id,
	]


func _extract_player_stats_summary() -> Dictionary:
	var out := {}
	var rd = get_node_or_null("/root/RunData")
	if rd == null:
		return out
	if rd.has_method("get_player_weapons"):
		var ws = rd.call("get_player_weapons", 0)
		var wlist := []
		if typeof(ws) == TYPE_ARRAY:
			for w in ws:
				if w != null:
					wlist.append({
						"id": str(w.get("my_id")),
						"name": tr(str(w.get("name"))) if w.get("name") != null else str(w.get("my_id")),
						"tier": int(w.get("tier") if w.get("tier") != null else 0),
						"sets": _extract_set_ids(w.get("sets")),
					})
		out["weapons"] = wlist
	if rd.has_method("get_player_character"):
		var ch = rd.call("get_player_character", 0)
		if ch != null:
			out["character"] = str(ch.get("my_id"))
			out["character_name"] = tr(str(ch.get("name"))) if ch.get("name") != null else str(ch.get("my_id"))
	if rd.has_method("get_player_effects"):
		var eff = rd.call("get_player_effects", 0)
		if typeof(eff) == TYPE_DICTIONARY:
			var keys := [
				"stat_max_hp", "stat_hp_regeneration", "stat_lifesteal",
				"stat_percent_damage", "stat_melee_damage", "stat_ranged_damage",
				"stat_elemental_damage", "stat_attack_speed", "stat_crit_chance",
				"stat_engineering", "stat_range", "stat_armor", "stat_dodge",
				"stat_speed", "stat_luck", "stat_harvesting"
			]
			var stats := {}
			for k in keys:
				if eff.has(k):
					stats[k] = float(eff[k])
			out["values"] = stats
	return out


func _extract_set_ids(sets) -> Array:
	var res := []
	if typeof(sets) == TYPE_ARRAY:
		for s in sets:
			if s != null:
				res.append(str(s.get("my_id") if s.get("my_id") != null else s))
	return res


func _extract_shop(shop_node: Node) -> Dictionary:
	var res := {
		"items": [],
		"reroll_price": int(shop_node.get("_reroll_price") if shop_node.get("_reroll_price") != null else 0),
		"free_rerolls": int(shop_node.get("_free_rerolls") if shop_node.get("_free_rerolls") != null else 0),
	}
	var cont = shop_node.call("_get_shop_items_container", 0) if shop_node.has_method("_get_shop_items_container") else null
	if cont != null and is_instance_valid(cont):
		var idx := 0
		for child in cont.get_children():
			if child != null and is_instance_valid(child) and child.get("item_data") != null:
				var idata = child.get("item_data")
				var is_weapon := (idata.get("weapon_id") != null) or (str(idata.get_script().resource_path).find("weapon") >= 0 if idata.get_script() != null else false)
				var raw_id := str(idata.get("my_id") if idata.get("my_id") != null else "")
				var raw_name := str(idata.get("name") if idata.get("name") != null else raw_id)
				var tags := []
				var raw_tags = idata.get("tags")
				if typeof(raw_tags) == TYPE_ARRAY:
					for t in raw_tags:
						tags.append(str(t))
				res["items"].append({
					"index": idx,
					"id": raw_id,
					"name": tr(raw_name),
					"active": bool(child.get("active")),
					"locked": bool(child.get("locked")),
					"value": int(child.get("value") if child.get("value") != null else 0),
					"tier": int(idata.get("tier") if idata.get("tier") != null else 0),
					"is_weapon": is_weapon,
					"sets": _extract_set_ids(idata.get("sets")),
					"tags": tags,
					"effects_text": _extract_effects_text(idata),
				})
				idx += 1
	res["stats"] = _extract_player_stats_summary()
	return res


func _extract_effects_text(idata) -> String:
	var parts := []
	var effs = idata.get("effects")
	if typeof(effs) == TYPE_ARRAY:
		for ef in effs:
			if ef != null:
				var key := str(ef.get("key") if ef.get("key") != null else "")
				var val = ef.get("value")
				if key != "" and val != null:
					parts.append("%s:%s" % [key, str(val)])
	return ", ".join(parts)


func _extract_upgrades(upg_node: Node) -> Dictionary:
	var res := {
		"showing_item": false,
		"choices": [],
		"item": null,
	}
	var pc = upg_node.call("_get_player_container", 0) if upg_node.has_method("_get_player_container") else null
	if pc == null or not is_instance_valid(pc):
		return res
	var cdata = pc.get("_item_data")
	var items_cont = pc.get("_items_container")
	if items_cont != null and is_instance_valid(items_cont) and items_cont.visible and cdata != null:
		res["showing_item"] = true
		var raw_id := str(cdata.get("my_id") if cdata.get("my_id") != null else "")
		var raw_name := str(cdata.get("name") if cdata.get("name") != null else raw_id)
		res["item"] = {
			"id": raw_id,
			"name": tr(raw_name),
			"tier": int(cdata.get("tier") if cdata.get("tier") != null else 0),
			"effects_text": _extract_effects_text(cdata),
		}
		return res

	var choices := []
	if pc.has_method("_get_upgrade_uis"):
		var uis = pc.call("_get_upgrade_uis")
		if typeof(uis) == TYPE_ARRAY:
			for i in range(uis.size()):
				var u = uis[i]
				if u != null and is_instance_valid(u) and u.visible:
					var ud = u.get("upgrade_data")
					if ud != null:
						choices.append({
							"index": i,
							"id": str(ud.get("my_id") if ud.get("my_id") != null else ""),
							"name": tr(str(ud.get("name"))) if ud.get("name") != null else "",
							"tier": int(ud.get("tier") if ud.get("tier") != null else 0),
							"effects_text": _extract_effects_text(ud),
						})
	res["choices"] = choices
	res["reroll_price"] = int(pc.get("_reroll_price") if pc.get("_reroll_price") != null else 0)
	res["stats"] = _extract_player_stats_summary()
	return res


# ============================================================
# UI / SHOP / UPGRADE COMMANDS
# ============================================================

func _get_shop_item_node(idx: int) -> Node:
	if _cached_shop == null or not is_instance_valid(_cached_shop):
		return null
	if not _cached_shop.has_method("_get_shop_items_container"):
		return null
	var cont = _cached_shop.call("_get_shop_items_container", 0)
	if cont == null or not is_instance_valid(cont):
		return null
	var items := []
	for child in cont.get_children():
		if child != null and is_instance_valid(child) and child.get("item_data") != null:
			items.append(child)
	if idx >= 0 and idx < items.size():
		return items[idx]
	return null


func _cmd_shop_buy(idx: int) -> void:
	var si := _get_shop_item_node(idx)
	if si == null or not bool(si.get("active")):
		return
	var btn = si.get("_button")
	if btn != null and is_instance_valid(btn) and btn.has_signal("pressed"):
		btn.emit_signal("pressed")
	elif si.has_signal("buy_button_pressed"):
		si.emit_signal("buy_button_pressed", si)


func _cmd_shop_lock(idx: int) -> void:
	var si := _get_shop_item_node(idx)
	if si == null:
		return
	if si.has_method("change_lock_status"):
		si.call("change_lock_status")


func _cmd_shop_reroll() -> void:
	if _cached_shop != null and is_instance_valid(_cached_shop) and _cached_shop.has_method("_on_RerollButton_pressed"):
		_cached_shop.call("_on_RerollButton_pressed", 0)


func _cmd_shop_go() -> void:
	if _cached_shop != null and is_instance_valid(_cached_shop) and _cached_shop.has_method("_on_GoButton_pressed"):
		_cached_shop.call("_on_GoButton_pressed", 0)


func _cmd_upgrade_choose(idx: int) -> void:
	if _cached_upgrades == null or not is_instance_valid(_cached_upgrades):
		return
	var pc = _cached_upgrades.call("_get_player_container", 0)
	if pc == null or not is_instance_valid(pc):
		return
	if pc.has_method("_get_upgrade_uis"):
		var uis = pc.call("_get_upgrade_uis")
		if typeof(uis) == TYPE_ARRAY and idx >= 0 and idx < uis.size():
			var u = uis[idx]
			if u != null and is_instance_valid(u):
				var ud = u.get("upgrade_data")
				if ud != null and pc.has_signal("choose_button_pressed"):
					pc.emit_signal("choose_button_pressed", ud)


func _cmd_upgrade_reroll() -> void:
	if _cached_upgrades == null or not is_instance_valid(_cached_upgrades):
		return
	var pc = _cached_upgrades.call("_get_player_container", 0)
	if pc != null and is_instance_valid(pc):
		var btn = pc.get("_reroll_button")
		if btn != null and is_instance_valid(btn) and btn.has_signal("pressed"):
			btn.emit_signal("pressed")


func _cmd_crate_take() -> void:
	if _cached_upgrades == null or not is_instance_valid(_cached_upgrades):
		return
	var pc = _cached_upgrades.call("_get_player_container", 0)
	if pc != null and is_instance_valid(pc):
		var btn = pc.get("_take_button")
		if btn != null and is_instance_valid(btn) and btn.has_signal("pressed"):
			btn.emit_signal("pressed")


func _cmd_crate_discard() -> void:
	if _cached_upgrades == null or not is_instance_valid(_cached_upgrades):
		return
	var pc = _cached_upgrades.call("_get_player_container", 0)
	if pc != null and is_instance_valid(pc):
		var btn = pc.get("_discard_button")
		if btn != null and is_instance_valid(btn) and btn.has_signal("pressed"):
			btn.emit_signal("pressed")
