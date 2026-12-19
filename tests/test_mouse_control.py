import unittest
from unittest.mock import call, patch

from bot.MouseControl import MouseControl, win32con
from bot.config import parse_mouse_waypoints


class MouseControlTests(unittest.TestCase):
    @patch("bot.MouseControl.time.sleep")
    @patch("bot.MouseControl.win32api.mouse_event")
    @patch("bot.MouseControl.win32api.SetCursorPos")
    @patch("bot.MouseControl.win32api.GetCursorPos", return_value=(0, 10))
    def test_cursor_glides_to_source_before_dragging_through_waypoint(self, position, cursor, button, sleep):
        timeline = []
        cursor.side_effect = lambda point: timeline.append(point)
        button.side_effect = lambda event, *_: timeline.append(event)
        self.assertTrue(MouseControl().drag_piece(
            (10, 10), (110, 10), 300, parse_mouse_waypoints("0.5:0.2"), lambda: True
        ))
        self.assertEqual(timeline[:3], [(5, 10), (10, 10), win32con.MOUSEEVENTF_LEFTDOWN])
        self.assertIn(call((60, 30)), cursor.call_args_list)
        self.assertEqual(cursor.call_args, call((110, 10)))
        self.assertEqual(button.call_args_list, [
            call(win32con.MOUSEEVENTF_LEFTDOWN, 0, 0),
            call(win32con.MOUSEEVENTF_LEFTUP, 0, 0),
        ])
        self.assertGreater(sleep.call_count, 1)

    @patch("bot.MouseControl.time.sleep")
    @patch("bot.MouseControl.win32api.mouse_event")
    @patch("bot.MouseControl.win32api.SetCursorPos")
    @patch("bot.MouseControl.win32api.GetCursorPos", return_value=(10, 10))
    def test_cancelled_drag_returns_to_source_and_releases(self, position, cursor, button, sleep):
        active = iter((True, True, False))
        self.assertFalse(MouseControl().drag_piece(
            (10, 10), (110, 10), 600, (), lambda: next(active)
        ))
        self.assertEqual(cursor.call_args, call((10, 10)))
        self.assertEqual(button.call_args, call(win32con.MOUSEEVENTF_LEFTUP, 0, 0))

    @patch("bot.MouseControl.time.sleep")
    @patch("bot.MouseControl.win32api.mouse_event")
    @patch("bot.MouseControl.win32api.SetCursorPos")
    @patch("bot.MouseControl.win32api.GetCursorPos", return_value=(0, 10))
    def test_cancel_during_approach_does_not_press_button(self, position, cursor, button, sleep):
        active = iter((True, True, False))
        self.assertFalse(MouseControl().drag_piece(
            (10, 10), (110, 10), 300, (), lambda: next(active)
        ))
        self.assertEqual(cursor.call_args_list, [call((5, 10))])
        button.assert_not_called()
