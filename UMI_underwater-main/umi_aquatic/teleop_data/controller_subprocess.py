import os
import time
import threading
import json
import numpy as np
from multiprocessing.connection import Listener
from pynput import keyboard
from collections import deque
import sys

# Add the repository root for local imports.
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from qysea.sdk.manage import QY_Rov_Manage
from qysea.sdk.manage.QY_RovController_Manage import QYRovControllerManage
from xbox import XboxController

class ControllerSubprocess:
    def __init__(self):
        self.stopped = False
        self.mode = "manual"
        self.latest_xbox_action = np.zeros(14)
        self.prev_gripper_state = 'neutral'
        self.GRIPPER_DELAY = 0.85
        self.action_history = deque(maxlen=3)
        
        # State tracking for data collection coordination
        self.recording_mode = False
        self.auto_positioning = False
        
        self._initialize_rov()
        self.xbox = XboxController()
        print("ROV controller initialized")

    def _initialize_rov(self):
        """Initialize ROV hardware components"""
        try:
            self.qy_rov_pa_manage = QY_Rov_Manage.QYRovParameterManage()
            self.qy_rov_pa_manage.set_rov_controller_operation('UAV_USA')
            self.qy_rov_pa_manage.set_throttle_curvature_and_limit(0, 100)
            self.qy_rov_pa_manage.set_rotate_curvature_and_limit(0, 50)
            self.qy_rov_pa_manage.set_rov_posture_original()
            
            self.qy_rov_controller_manage = QYRovControllerManage()
            self.qy_rov_controller_manage.set_remote_control_status("ON")
            self.qy_rov_controller_manage.set_right_wave_left_right(2000)
            time.sleep(0.5)
            self.qy_rov_controller_manage.set_right_wave_left_right(1500)
            print("ROV hardware initialized successfully")
        except Exception as e:
            print(f"ROV initialization error: {e}")
            raise

    def _smooth_action(self, action):
        """Apply temporal smoothing to actions with shape validation"""
        # Ensure action is always 14 elements.
        if len(action) != 14:
            if len(action) > 14:
                action = action[:14]  # Truncate to 14 elements.
            else:
                # Pad with zeros to reach 14 elements.
                padded_action = np.zeros(14)
                padded_action[:len(action)] = action
                action = padded_action
        
        self.action_history.append(action.copy())
        
        if len(self.action_history) > 1:
            weights = np.array([0.2, 0.3, 0.5])[-len(self.action_history):]
            weights = weights / weights.sum()
            smoothed = np.zeros(14)  # Explicitly set to 14 elements.
            
            for hist_action, weight in zip(self.action_history, weights):
                # Ensure each historical action is also 14 elements.
                if len(hist_action) != 14:
                    if len(hist_action) > 14:
                        hist_action = hist_action[:14]
                    else:
                        padded_hist = np.zeros(14)
                        padded_hist[:len(hist_action)] = hist_action
                        hist_action = padded_hist
                
                smoothed += hist_action * weight
            
            return smoothed
        
        return action


    def send_action_to_rov(self, action, apply_smoothing=True):
        """Send action to ROV with optional smoothing"""
        try:
            if apply_smoothing:
                action = self._smooth_action(action)
            # Gripper logic.
            gripper_state = 'neutral'
            if len(action) > 5 and action[5] > 0.40:
                gripper_state = 'close'
            elif len(action) > 6 and action[6] > 0.40:
                gripper_state = 'open'

            if gripper_state != self.prev_gripper_state:
                if gripper_state == 'close':
                    self.qy_rov_controller_manage.set_right_wave_left_right(1000)
                elif gripper_state == 'open':
                    self.qy_rov_controller_manage.set_right_wave_left_right(2000)
                else:
                    self.qy_rov_controller_manage.set_right_wave_left_right(1500)
                time.sleep(self.GRIPPER_DELAY)
                self.prev_gripper_state = gripper_state

            # Send movement commands with bounds checking.
            self.qy_rov_controller_manage.set_left_joystick_left_right(
                int(np.clip(action[0] * 200 + 1500, 1000, 2000)))
            self.qy_rov_controller_manage.set_left_joystick_up_down(
                int(np.clip(action[1] * 200 + 1500, 1000, 2000)))
            self.qy_rov_controller_manage.set_right_joystick_left_right(
                int(np.clip(action[2] * 300 + 1500, 1000, 2000)))
            self.qy_rov_controller_manage.set_right_joystick_up_down(
                int(np.clip(action[3] * 500 + 1500, 1000, 2000))) 
            self.qy_rov_controller_manage.set_left_wave_left_right(
                int(np.clip(action[4] * 200 + 1500, 1000, 2000)))

            # Handle additional controls.
            if len(action) > 7 and action[7] == 1:
                self.qy_rov_controller_manage.set_keep_depth_button(1)
            elif len(action) > 8 and action[8] == 1:
                self.qy_rov_controller_manage.set_keep_depth_button(0)
                
            if len(action) > 9 and action[9] == 1:
                self.qy_rov_controller_manage.set_rc_lock_button(0)
            elif len(action) > 10 and action[10] == 1:
                self.qy_rov_controller_manage.set_rc_lock_button(1)
                
            if len(action) > 11 and action[11] == 1:
                self.qy_rov_controller_manage.set_right_switch(0)
            elif len(action) > 12 and action[12] == 1:
                self.qy_rov_controller_manage.set_right_switch(1)
                
            if len(action) > 13 and action[13] == 1:
                self.qy_rov_pa_manage.set_rov_posture_original()
                
        except Exception as e:
            print(f"Error sending action to ROV: {e}")

    def reset_robot_position(self):
        """Reset robot to original position"""
        try:
            print("Resetting robot to original position...")
            self.qy_rov_pa_manage.set_rov_posture_original()
            time.sleep(1.0)  # Give time for reset.
            print("Robot position reset complete")
        except Exception as e:
            print(f"Error resetting robot position: {e}")

    def _xbox_input_thread(self):
        """Continuously read Xbox controller input"""
        while not self.stopped:
            try:
                self.latest_xbox_action = self.xbox.get_controller_input()
                time.sleep(0.005)
            except Exception as e:
                print(f"Xbox input error: {e}")
                time.sleep(0.1)

    def _manual_control_thread(self):
        """Manual control loop using Xbox controller"""
        while not self.stopped:
            # Only send manual commands when explicitly in manual mode.
            if self.mode == "manual" and not self.auto_positioning:
                self.send_action_to_rov(self.latest_xbox_action)
            time.sleep(1/30)


    def _automatic_control_thread(self, conn):
        """Handle automatic control commands with acknowledgments"""
        while not self.stopped:
            try:
                if conn.poll(0.0001):  # Reduced polling timeout for faster response.
                    message = conn.recv()
                    
                    if message == 'close':
                        break
                    elif message == 'set_mode_automatic':
                        self.mode = "automatic"
                        self.auto_positioning = True
                        print("Mode set to AUTOMATIC via connection")
                        try:
                            conn.send('ack_automatic')
                        except Exception as e:
                            print(f"Failed to send ack: {e}")
                        continue

                    elif message == 'set_mode_manual':
                        self.mode = "manual"
                        self.auto_positioning = False
                        print("Mode set to MANUAL via connection")
                        try:
                            conn.send('ack_manual')
                        except Exception as e:
                            print(f"Failed to send ack: {e}")
                        continue

                    
                    # Only process action commands in automatic mode.
                    if self.mode == "automatic":
                        try:
                            action = np.array(json.loads(message))
                            if len(action) == 14:
                                self.send_action_to_rov(np.array(action), apply_smoothing=True)
                            else:
                                raise ValueError("Invalid action format")
                        except (json.JSONDecodeError, ValueError) as e:
                            print(f"Invalid action data: {e}")

                
            except (EOFError, ConnectionResetError) as e:
                print(f"Connection lost: {e}")
                break
            except Exception as e:
                print(f"Automatic control error: {e}")
                time.sleep(0.01)
        try:
            conn.close()
        except Exception:
            pass


    def _keyboard_listener_thread(self):
        """Listen for keyboard commands"""
        def on_press(key):
            try:
                if key.char == 'r':
                    # Switch to automatic mode.
                    if not self.auto_positioning:
                        self.reset_robot_position()
                        self.mode = "automatic"
                        self.auto_positioning = True
                        print("Controller: Auto positioning mode activated")
                    else:
                        print("Controller: Already in auto mode")
                        
                elif key.char == 'm':
                    # Switch to manual mode.
                    self.recording_mode = False

                    if self.auto_positioning:
                        self.mode = "manual"
                        self.auto_positioning = False
                        print("Controller: Switched to manual control")
                    else:
                        print("Controller: Already in manual mode")
                        
                elif key.char == 'a':
                    # Self-supervise mode is handled by the main process.
                    print("Controller: Self-supervise mode request acknowledged")
                        
                elif key.char == 'c':
                    # Start recording and force manual mode.
                    if self.auto_positioning:
                        self.mode = "manual"
                        self.auto_positioning = False
                        print("Switched to MANUAL mode for recording")
                    self.recording_mode = True
                    print("Controller: Ready for recording episode")
                    
                elif key.char == 's':
                    self.recording_mode = False
                    print("Controller: Recording stopped")
                    
                elif key.char == 'd':
                    print("Controller: Episode deletion acknowledged")
                    
                elif key.char == 'q':
                    print("Controller: Stopping...")
                    self.stopped = True
                    return False
                    
            except AttributeError:
                if key == keyboard.Key.esc:
                    self.stopped = True
                    return False

        with keyboard.Listener(on_press=on_press) as listener:
            listener.join()



    def run(self, address=('localhost', 8080)):
        """Start the controller subprocess"""
        print("=" * 60)
        print("Controls:")
        print(" 'c' - Start recording episode (switches to manual if in auto mode)")
        print(" 's' - Stop recording episode")
        print(" 'd' - Delete most recent episode")
        print(" 'r' - Switch to auto positioning mode")
        print(" 'a' - Self-supervise mode (object centering)")
        print(" 'm' - Switch to manual mode")
        print(" 'q' - Quit")
        print("=" * 60)

        threads = [
            threading.Thread(target=self._xbox_input_thread, daemon=True),
            threading.Thread(target=self._manual_control_thread, daemon=True),
            threading.Thread(target=self._keyboard_listener_thread, daemon=True)
        ]

        for thread in threads:
            thread.start()

        with Listener(address) as listener:
            print(f"Controller listening on {address}")
            try:
                while not self.stopped:
                    try:
                        conn = listener.accept()
                        print("Connection established with data collector")
                        self._automatic_control_thread(conn)
                        conn.close()
                        print("Connection closed")
                    except Exception as e:
                        print(f"Connection handling error: {e}")
                    time.sleep(0.1)
            except KeyboardInterrupt:
                print("Interrupted by user")
            finally:
                self.cleanup()

    def cleanup(self):
        """Clean up resources"""
        self.stopped = True
        try:
            self.qy_rov_controller_manage.set_remote_control_status("OFF")
            print("ROV controller shutdown complete")
        except Exception as e:
            print(f"Cleanup error: {e}")

if __name__ == '__main__':
    controller = ControllerSubprocess()
    try:
        controller.run(('localhost', 8080))
    except KeyboardInterrupt:
        print("Controller interrupted")
    finally:
        controller.cleanup()
