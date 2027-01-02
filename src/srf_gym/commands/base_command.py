"""BaseCommand — 판마다 줄 명령 (장면 · 길 · 쥘 자리) 을 뽑는 것. 과제의 command.py 가 상속한다."""
from abc import ABC, abstractmethod


class BaseCommand(ABC):
    @abstractmethod
    def sample(self, k, generator):
        """k 개를 뽑는다. 난수는 generator 에서만 (같은 씨 = 같은 결과). 무엇을 내는지는 과제가 정한다."""
