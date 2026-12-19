import math
import time

import win32api
import win32con

class MouseControl:

    def mousePos(self, x, y):
        win32api.SetCursorPos((x, y))


    def mouseClick(self):
        win32api.mouse_event(win32con.MOUSEEVENTF_LEFTDOWN, 0, 0)
        time.sleep(0.1)
        win32api.mouse_event(win32con.MOUSEEVENTF_LEFTUP, 0, 0)

    def move_cursor(self, destination, speed, can_continue):
        return self._move_segment(win32api.GetCursorPos(), destination, speed, can_continue)

    def _move_segment(self, start, end, speed, can_continue):
        if not can_continue():
            return False
        duration = math.dist(start, end) / speed
        if duration == 0:
            return True
        steps = math.ceil(duration * 60)
        for step in range(1, steps + 1):
            time.sleep(duration / steps)
            if not can_continue():
                return False
            fraction = step / steps
            self.mousePos(
                round(start[0] + fraction * (end[0] - start[0])),
                round(start[1] + fraction * (end[1] - start[1])),
            )
        return True

    def drag_piece(self, source, destination, speed, waypoints, can_continue):
        if not self.move_cursor(source, speed, can_continue):
            return False
        dx = destination[0] - source[0]
        dy = destination[1] - source[1]
        path = [
            (source[0] + progress * dx - offset * dy,
             source[1] + progress * dy + offset * dx)
            for progress, offset in waypoints
        ]
        path.append(destination)
        win32api.mouse_event(win32con.MOUSEEVENTF_LEFTDOWN, 0, 0)
        try:
            previous = source
            for point in path:
                if not self._move_segment(previous, point, speed, can_continue):
                    self.mousePos(*source)
                    return False
                previous = point
            return True
        finally:
            win32api.mouse_event(win32con.MOUSEEVENTF_LEFTUP, 0, 0)
