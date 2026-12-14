from shop.pricing import apply_tax


class Cart:
    def __init__(self):
        self.items = []

    def add(self, name, price):
        self.items.append((name, price))

    def total(self):
        return apply_tax(sum(p for _, p in self.items))
