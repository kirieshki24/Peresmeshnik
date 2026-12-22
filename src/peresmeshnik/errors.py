class PeresmeshnikError(Exception):
    pass


class InvalidAudioError(PeresmeshnikError):
    pass


class InvalidTextError(PeresmeshnikError):
    pass


class EngineUnavailableError(PeresmeshnikError):
    pass
