"""Integration checks with no Windows handle and no real game input."""
import unittest
from unittest.mock import Mock, patch
from tempfile import TemporaryDirectory
from pathlib import Path
from cv_bot import runner
from cv_bot.strategy import Strategy


class RunnerTests(unittest.TestCase):
    def test_no_win_from_wave_or_missing_ocr(self):
        for w,t in [(19,""),(20,"第20波"),(19,"胜利")]:
            self.assertEqual(runner.classify_result(w,t),"unverified")
        self.assertEqual(runner.classify_result(20,"战败 胜利"),"defeat")
        self.assertEqual(runner.classify_result(20,"胜 利"),"victory_candidate")

    def test_retry_is_fail_closed(self):
        self.assertIsNone(runner.retry_no_button([]))
        self.assertIsNone(runner.retry_no_button([(640,490,"否",.92)]))
        self.assertEqual(runner.retry_no_button([(640,490,"否",.92),(640,435,"是",.91)]),(640,490))

    @patch.object(runner.time,"sleep")
    def test_profile_menu(self, _):
        cap,shop=Mock(),Mock()
        cap.rect=(0,0,1280,800)
        shop.classify_screen.side_effect=["character_select","danger_select"]
        config=Strategy("demo",(40,50),((300,400),),object,object,object)
        runner.select_nightmare_and_start(cap,Mock(),shop,config)
        self.assertEqual([x.args[1:] for x in cap.click.call_args_list],
                         [(40,50),(300,400),config.difficulty])

    @patch.object(runner,"Narrator")
    def test_mock_session(self, _):
        cap=Mock()
        cap.rect=(0,0,1280,800)
        config=Strategy("mock",(1,1),(),Mock,Mock,Mock)
        with TemporaryDirectory() as path, patch.object(runner,"LOG_DIR",Path(path)), patch.object(runner,"REC_DIR",Path(path)):
            result=runner.play_run(cap,config,max_seconds=0,record=False)
            self.assertEqual(result["outcome"],"timeout")
            self.assertIn("mock",Path(result["log"]).read_text("utf8"))
        cap.recorder.assert_not_called()
        cap.click.assert_not_called()
        cap.keys.return_value.release_all.assert_called_once()
        cap.close.assert_called_once()

