"""Admission and accounting for recovery in a single plain Native run."""

from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class CapacityFailure:
    messages: int
    input_tokens: int
    limit: int

    def __post_init__(self):
        if self.input_tokens <= self.limit:
            raise ValueError("recovery requires a request exceeding the input budget")


class NativeRecovery:
    """Keep ordinary execution intact until the transport would reject it.

    Recovery strategies produce views, never actions. They have no access to
    the verifier, model client, or workspace. The caller still owns the loop.
    """

    def __init__(self, policy):
        self.policy = policy
        self.failure = None
        self.events = []

    @property
    def monitor_stalls(self):
        return self.policy.detect_stalls and self.failure is not None

    def project(self, window, messages):
        if not self.policy.compact_history:
            return messages
        if self.failure is None:
            tokens = window.count(messages)
            if tokens <= window.limit:
                return messages
            self.failure = CapacityFailure(len(messages), tokens, window.limit)

        # Try a specialized view only after admission. Declining it must leave
        # the regular compression cursor and the action history untouched.
        if self.monitor_stalls:
            retry = window.truncation_retry(messages)
            if retry is not None and self._admissible(window, messages, retry):
                return self._record("refocus", messages, retry)
        return self._record("compact", messages, window.compact(messages))

    @staticmethod
    def _admissible(window, messages, packet):
        """Optional views must preserve the task, protocol, and a feedback turn."""
        return (
            len(packet) > 2
            and packet[:2] == messages[:2]
            and packet[-1]["role"] == "user"
            and window.count(packet) <= window.limit
        )

    def _record(self, route, messages, packet):
        self.events.append(dict(route=route, messages=len(messages), retained=len(packet)))
        return packet

    def report(self):
        return dict(
            reason="input_capacity" if self.failure else None,
            first_overflow=asdict(self.failure) if self.failure else None,
            projections=self.events.copy(),
        )
