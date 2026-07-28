class Maths:
    def __init__(self,*args):
        self.args = args
    

    def add(self):
        return sum(self.args)
    def subtract(self):
        result = self.args[0]
        for num in self.args[1:]:
            result -= num
        return result
    def multi(self):
        result = 1
        for num in self.args:
            result *= num
        return result
    