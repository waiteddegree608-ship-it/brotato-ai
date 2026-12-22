from pathlib import Path
from pack56 import edit
import shutil,json,cv2
from audit48 import read
r=Path("takeover_backup/night68")
src=Path('cv_bot/carbon_shop.py')
bak=r/src.name
if not bak.exists():shutil.copyfile(src,bak)
assert src.read_bytes()==bak.read_bytes()
s=bak.read_text('utf8')
s=edit(s,'        piggy_reserve, piggy_emergency = self._piggy_bank_policy(wave, stats, weapons_owned, gold)','''        piggy_reserve, piggy_emergency = self._piggy_bank_policy(wave, stats, weapons_owned, gold)
        # Budget the next fight first. Re-evaluate after each purchase so
        # an already repaired build can resume saving the remaining balance.
        weak = []
        if 7 <= wave <= 18 and weapons_owned >= 6:
            for key, goal in (("远程伤害", wave-1), ("攻击速度", min(50, 3*wave+5)),
                              ("护甲", wave//2), ("最大生命值", 18+2*wave),
                              ("速度", 12 if wave>=9 else 8)):
                if stats.get(key,999) < goal:
                    weak.append(key)
            if max(stats.get("生命窃取",99),stats.get("生命再生",99)) < 4:
                weak.append("回复")
        urgent_shop = bool(weak) and wave in (10,11,14,15,16,17,18)
        search = urgent_shop or (bool(weak) and self.has_piggy_bank and wave>=7)
        if search and self.has_piggy_bank and gold is not None:
            # 20% of opening balance at most before high-risk fights.
            initial = self.ocr._savings.get("opening",gold)
            piggy_reserve = min(piggy_reserve, min(160, initial//5) if urgent_shop
                                else min(300, initial*2//5))
            print(f"[bank-search] W{wave} gaps={weak} floor={piggy_reserve} gold={gold}")''')
s=edit(s,'        if reroll_btn and rerolls_done < max_rerolls and locked_count < 3:', '''        # Only pay higher refresh costs while a useful item remains affordable.
        funded = (search and gold is not None and 0 <= reroll_cost < 900
                  and gold - reroll_cost >= piggy_reserve + max(95, 9*wave))
        if funded:
            max_rerolls = max(max_rerolls, 6 if urgent_shop else 4)
        if reroll_btn and rerolls_done < max_rerolls and locked_count < 3:''')
s=edit(s,'reroll_cost > int(8 + wave * 1.25):','reroll_cost > (int(8 + wave * 1.25) + (12 if funded and urgent_shop else 0)):')
s=edit(s,'                early = 6.2 if wave <= 4 else 4.6','                early = 7.2 if wave <= 3 else (6.2 if wave == 4 else 4.6)')
s=edit(s,'            if val < 0:', '''            if stat_name == "幸运" and val < 0 and 7 <= wave <= 12:
                total += val * (6. if stats.get("幸运",0)<=0 else 3.)
                continue
            if val < 0:''')
s=edit(s,'                pinfo = card_price_btns[i]', '''                # Don't stack another luck penalty once kiting speed is met.
                if ("惊恐的洋葱" in t and 7<=wave<=12 and stats.get("速度",0)>=14
                        and stats.get("幸运",0)<0):
                    sc = 0.
                pinfo = card_price_btns[i]''')
s=edit(s,'                # Gold-efficiency adjustment for Tier-2 passives', '''                if (weapons_owned==6 and wave<=10 and "壁虎宝宝" in t and
                        price_val is not None and price_val<=60 and gold is not None
                        and gold-price_val >= piggy_reserve+135):
                    sc = max(sc, 58.)
                # Gold-efficiency adjustment for Tier-2 passives''')
(r/'shop68.py').write_text(s,'utf8')
from takeover_backup.night68.carbon_shop import CarbonShopBrain as Old
from takeover_backup.night68.shop68 import CarbonShopBrain as New
a,b=Old(),New()
for f in sorted(r.glob('f*.json')):
 n,t=f.stem[1:].split('_'); n=int(n);t=float(t)
 x=next(x for x in read(n)[0] if x.get('t')==t and x['event'] in ('shop','upgrade'))
 w=x['wave'];items=json.loads(f.read_text('utf8'));im=cv2.imread(str(f.with_suffix('.png')))
 choices=[]
 for p in a,b:
    p.reset_run();p.last_stats=x['stats'].copy();p.has_piggy_bank=n==60 or (n==68 and w>=6)
    if p.has_piggy_bank:
        opening,target=(686,377) if n==60 else {8:(528,290),9:(561,418),10:(899,520)}.get(w,(188,103))
        p.ocr._savings=dict(wave=w,opening=opening,target=target)
    rolls={708.5:2,599.4:3,501.3:2,685.2:1}.get(t,0)
    ans=p.pick_best_upgrade(items,w,im) if x['event']=='upgrade' else p.decide_shop_click(items,0,{},im,w,rolls)
    choices.append(ans[2][:25])
    if p==b and t==708.5:
        assert '壁虎' in ans[2] or '刷新' in ans[2]
        # Remove purchased item from OCR list for a control-flow regression test.
        rem=[(x,y,"481" if t0=="528" else t0,c) for x,y,t0,c in items if not (500<x<735 and 120<y<500)]
        after=p.decide_shop_click(rem,1,{},im,w,2);print('after gecko',after);assert after[3]=='reroll'
 print(n,t,*choices,flush=True)
