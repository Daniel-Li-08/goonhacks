#!/usr/bin/env python3
"""
Simple Raspberry Pi robot client that polls a Flask server for movement commands
and drives a differential-drive robot using gpiozero.

- Commands expected from server: forward, turn_left, turn_right, stop, wait, exit
- Polls GET /get_command on the server at a configurable interval
- Applies motor actions idempotently (won't re-apply same command each tick)

Setup on Raspberry Pi:
  sudo apt update
  sudo apt install -y python3-gpiozero python3-requests
  # Or: pip install gpiozero requests

Pin mapping: update the GPIO pins below for your motor driver. Tested with L298N/L9110S style H-bridge.
If your wiring is inverted, set invert flags or swap pins.
"""
import os
import time
import requests

try:
    from gpiozero import Motor
except Exception:
    Motor = None
    print("gpiozero not available; running in DRY RUN mode (no GPIO). Install: sudo apt install python3-gpiozero")

# =====================
# Configuration
# =====================
SERVER = os.getenv('SERVER_URL', 'http://127.0.0.1:1909')  # e.g., http://192.168.1.42:1909
POLL_INTERVAL = float(os.getenv('POLL_INTERVAL', '0.3'))   # seconds
REQUEST_TIMEOUT = float(os.getenv('REQUEST_TIMEOUT', '2'))

# Motor GPIO pins (BCM numbering) - CHANGE for your wiring
LEFT_FORWARD_PIN  = int(os.getenv('LEFT_FORWARD_PIN',  '17'))
LEFT_BACKWARD_PIN = int(os.getenv('LEFT_BACKWARD_PIN', '27'))
RIGHT_FORWARD_PIN  = int(os.getenv('RIGHT_FORWARD_PIN',  '23'))
RIGHT_BACKWARD_PIN = int(os.getenv('RIGHT_BACKWARD_PIN', '24'))

# Speeds (0.0 - 1.0)
FWD_SPEED = float(os.getenv('FWD_SPEED', '0.6'))
TURN_SPEED = float(os.getenv('TURN_SPEED', '0.55'))

# Safety: stop if no command change or contact for this many seconds
WATCHDOG_SECS = float(os.getenv('WATCHDOG_SECS', '2.5'))

# =====================
# Hardware abstraction
# =====================
class Drive:
    def __init__(self):
        if Motor is None:
            self.left = None
            self.right = None
        else:
            # pwm=True enables variable speed
            self.left = Motor(forward=LEFT_FORWARD_PIN, backward=LEFT_BACKWARD_PIN, pwm=True)
            self.right = Motor(forward=RIGHT_FORWARD_PIN, backward=RIGHT_BACKWARD_PIN, pwm=True)

    def forward(self, speed=FWD_SPEED):
        if self.left and self.right:
            self.left.forward(speed)
            self.right.forward(speed)
        print(f"MOTOR: forward speed={speed}")

    def turn_left(self, speed=TURN_SPEED):
        if self.left and self.right:
            # left wheel slower/back, right forward to pivot
            self.left.backward(speed)
            self.right.forward(speed)
        print(f"MOTOR: turn_left speed={speed}")

    def turn_right(self, speed=TURN_SPEED):
        if self.left and self.right:
            self.left.forward(speed)
            self.right.backward(speed)
        print(f"MOTOR: turn_right speed={speed}")

    def stop(self):
        if self.left and self.right:
            self.left.stop()
            self.right.stop()
        print("MOTOR: stop")

# =====================
# Main loop
# =====================

def main():
    drive = Drive()
    last_applied = None
    last_seen_time = time.time()

    print(f"Polling server: {SERVER}/get_command")
    try:
        while True:
            try:
                r = requests.get(f"{SERVER}/get_command", timeout=REQUEST_TIMEOUT)
                r.raise_for_status()
                cmd = (r.json() or {}).get('command')
            except Exception as e:
                print(f"Request error: {e}")
                cmd = None

            now = time.time()

            # Watchdog: stop if we've not heard anything in a while
            if now - last_seen_time > WATCHDOG_SECS:
                if last_applied != 'stop':
                    drive.stop()
                    last_applied = 'stop'

            if cmd:
                last_seen_time = now
                # Map server command to action
                if cmd != last_applied:
                    if cmd == 'forward':
                        drive.forward()
                    elif cmd == 'turn_left':
                        drive.turn_left()
                    elif cmd == 'turn_right':
                        drive.turn_right()
                    elif cmd in ('wait', 'stop', 'exit'):
                        drive.stop()
                    else:
                        print(f"Unknown command: {cmd}")
                    last_applied = cmd
                else:
                    # Optional: maintain action if same command persists
                    pass

            time.sleep(POLL_INTERVAL)
    except KeyboardInterrupt:
        print("\nExiting...")
    finally:
        drive.stop()


if __name__ == '__main__':
    main()
