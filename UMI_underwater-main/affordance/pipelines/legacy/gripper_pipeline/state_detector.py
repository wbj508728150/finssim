"""
Gripper state detection using velocity-based state machine.

Detects gripper states (open, closing, closed, opening) from
openness values using a sliding window velocity analysis.
"""

from typing import List, Tuple

from .config import StateDetectionConfig
from .models import StateInfo, GripperStreak


class StateDetector:
    """
    Detects gripper states from openness values.

    Uses a velocity-based state machine:
    - OPEN: gripper is stationary and open
    - CLOSING: gripper is actively closing (negative velocity)
    - CLOSED: gripper stopped after closing, openness below threshold
    - OPENING: gripper is actively opening (positive velocity)

    Transitions follow a logical sequence:
    open -> closing -> closed -> opening -> open
    """

    def __init__(self, config: StateDetectionConfig = None):
        """
        Initialize the state detector.

        Args:
            config: State detection configuration. Uses defaults if None.
        """
        self.config = config or StateDetectionConfig()

    def detect_states(self, openness_values: List[float]) -> StateInfo:
        """
        Detect gripper states from openness values.

        Args:
            openness_values: List of openness values (0=closed, 1=open).
                            May contain None for missing frames.

        Returns:
            StateInfo containing states, velocities, and closed segments.
        """
        velocities = self._calculate_velocities(openness_values)
        raw_states = self._run_state_machine(openness_values, velocities)
        states = self._apply_min_duration_filter(raw_states)

        closed_frames = [i for i, s in enumerate(states) if s == 'closed']
        state_changes = self._find_state_changes(states)
        closed_segments = self._find_contiguous_segments(states, 'closed')

        return StateInfo(
            states=states,
            velocities=velocities,
            closed_frames=closed_frames,
            closed_segments=closed_segments,
            state_changes=state_changes
        )

    def create_streaks(self, state_info: StateInfo, num_frames: int) -> List[GripperStreak]:
        """
        Create GripperStreak objects from detected closed segments.

        Each streak spans from the previous open state through the closed
        segment to the next open state.

        Args:
            state_info: State detection results.
            num_frames: Total number of frames in the video.

        Returns:
            List of GripperStreak objects, one per closed segment.
        """
        streaks = []
        closed_segments = state_info.closed_segments

        for i, (first_closed, last_closed) in enumerate(closed_segments):
            # Start: beginning of closing phase (or video start)
            if i == 0:
                start_idx = 0
            else:
                prev_last_closed = closed_segments[i - 1][1]
                start_idx = prev_last_closed + 1

            # End: when gripper is fully open again (or video end)
            if i == len(closed_segments) - 1:
                end_idx = num_frames - 1
            else:
                next_first_closed = closed_segments[i + 1][0]
                end_idx = next_first_closed - 1

            streaks.append(GripperStreak(
                start_idx=start_idx,
                first_closed_idx=first_closed,
                last_closed_idx=last_closed,
                end_idx=end_idx
            ))

        return streaks

    def _calculate_velocities(self, openness_values: List) -> List[float]:
        """
        Calculate velocities using sliding window.

        Velocity = change in openness / number of frames over window.
        """
        window_size = self.config.window_size
        if window_size % 2 == 0:
            window_size += 1

        n = len(openness_values)
        half_window = window_size // 2
        velocities = []

        for i in range(n):
            start_idx = max(0, i - half_window)
            end_idx = min(n - 1, i + half_window)

            start_val = None
            end_val = None

            # Find first valid value from start
            for j in range(start_idx, i + 1):
                if openness_values[j] is not None:
                    start_val = openness_values[j]
                    start_idx = j
                    break

            # Find last valid value towards end
            for j in range(end_idx, i - 1, -1):
                if openness_values[j] is not None:
                    end_val = openness_values[j]
                    end_idx = j
                    break

            if start_val is not None and end_val is not None and end_idx > start_idx:
                velocity = (end_val - start_val) / (end_idx - start_idx)
                velocities.append(velocity)
            else:
                velocities.append(0.0)

        return velocities

    def _run_state_machine(
        self,
        openness_values: List,
        velocities: List[float]
    ) -> List[str]:
        """
        Run the state machine to classify each frame.

        State transitions:
        - open: if closing velocity -> closing
        - closing: if opening velocity -> opening; if stopped & low openness -> closed
        - closed: if opening velocity -> opening
        - opening: if closing velocity -> closing; if stopped -> open
        """
        states = []
        current_state = 'open'

        for i, velocity in enumerate(velocities):
            openness = openness_values[i] if openness_values[i] is not None else 1.0

            if current_state == 'open':
                if velocity < self.config.closing_velocity:
                    current_state = 'closing'

            elif current_state == 'closing':
                if velocity > self.config.opening_velocity:
                    current_state = 'opening'
                elif abs(velocity) < self.config.velocity_threshold:
                    if openness < self.config.closed_openness_threshold:
                        current_state = 'closed'

            elif current_state == 'closed':
                if velocity > self.config.opening_velocity:
                    current_state = 'opening'
                elif velocity < self.config.closing_velocity:
                    current_state = 'closing'

            elif current_state == 'opening':
                if velocity < self.config.closing_velocity:
                    current_state = 'closing'
                elif abs(velocity) < self.config.velocity_threshold:
                    current_state = 'open'

            states.append(current_state)

        return states

    def _apply_min_duration_filter(self, states: List[str]) -> List[str]:
        """
        Filter out state changes that don't persist long enough.

        Removes brief glitches where state flips for just a few frames.
        """
        min_duration = self.config.min_state_duration
        if min_duration <= 1:
            return states

        n = len(states)
        filtered = states.copy()

        i = 0
        while i < n:
            current_state = filtered[i]
            run_start = i

            # Find end of this run
            while i < n and filtered[i] == current_state:
                i += 1
            run_end = i
            run_length = run_end - run_start

            # If run is too short, replace with surrounding state
            if run_length < min_duration:
                prev_state = filtered[run_start - 1] if run_start > 0 else None
                next_state = filtered[run_end] if run_end < n else None
                replacement = prev_state if prev_state else (next_state if next_state else current_state)

                for j in range(run_start, run_end):
                    filtered[j] = replacement

        return filtered

    def _find_state_changes(self, states: List[str]) -> List[Tuple[int, str]]:
        """Find frame indices where state changes occur."""
        changes = []
        for i in range(1, len(states)):
            if states[i] != states[i - 1]:
                changes.append((i, states[i]))
        return changes

    def _find_contiguous_segments(
        self,
        states: List[str],
        target_state: str
    ) -> List[Tuple[int, int]]:
        """Find contiguous segments where state equals target."""
        segments = []
        n = len(states)
        i = 0

        while i < n:
            if states[i] == target_state:
                start = i
                while i < n and states[i] == target_state:
                    i += 1
                segments.append((start, i - 1))
            else:
                i += 1

        return segments
