from abc import ABC, abstractmethod
from typing import Dict, Any


class ModelInterface(ABC):
    @abstractmethod
    def predict(self, text: str, explain: bool = False) -> Dict[str, Any]:
        pass
