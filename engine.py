import math
import sys

sys.setrecursionlimit(10000)  # Increase recursion limit if needed

class Value:
    def __init__(self,data,_prev=()):
        self.data = float(data)
        self.grad = 0.0                 # how much the final output changes if this changes
        self._prev = _prev              # the Values this one was made from (its parents)
        self._backward = lambda : None  # how to pass my grad back to my parents

    def __repr__(self):
        return f"Value(data={self.data}, grad={self.grad})"

    def __add__(self,other):
        # __add__ teaches Python how to add two Values, and makes the answer remember how to 
        # pass feedback back to the two numbers that made it.
        other = other if isinstance(other,Value) else Value(other)
        out = Value(self.data+other.data,(self,other))

        def _backward():
            self.grad = self.grad + out.grad    # d(a+b)/da = 1
            other.grad = other.grad + out.grad  # d(a+b)/db = 1
        out._backward = _backward
        return out

    def __mul__(self,other):
        # __mul__ teaches Python how to multiply two Values, and makes the answer remember how to 
        # pass feedback back to the two numbers that made it.
        other = other if isinstance(other,Value) else Value(other)
        out = Value(self.data*other.data,(self,other))

        def _backward():
            self.grad = self.grad + (other.data * out.grad)   # d(a*b)/da = b
            other.grad = other.grad + (self.data * out.grad)  # d(a*b)/db = a
        out._backward = _backward
        return out
    
    def __pow__(self, k):                            
        #squares division and the norms
        assert isinstance(k, (int, float)), "only plain-number powers are supported"
        out = Value(self.data ** k, (self,))

        def _backward():
            self.grad += k * self.data ** (k - 1) * out.grad   # d(a^k)/da = k*a^(k-1)
        out._backward = _backward
        return out
    def exp(self):                                   # e ** a
        out = Value(math.exp(self.data), (self,))

        def _backward():
            self.grad += out.data * out.grad         # d(e^a)/da = e^a
        out._backward = _backward
        return out

    def log(self):                                   # ln a
        out = Value(math.log(self.data), (self,))

        def _backward():
            self.grad += out.grad / self.data        # d(ln a)/da = 1/a
        out._backward = _backward
        return out

    def tanh(self):                                  # tanh a
        out = Value(math.tanh(self.data), (self,))

        def _backward():
            self.grad += (1 - out.data ** 2) * out.grad   # d(tanh a)/da = 1 - tanh^2
        out._backward = _backward
        return out

    def __neg__(self):                # -a
        return self * -1

    def __sub__(self, other):         # a - b
        return self + (-other)

    def __truediv__(self, other):     # a / b
        return self * other ** -1

    def __radd__(self, other):        # 2 + a  (also lets sum() start from 0)
        return self + other

    def __rmul__(self, other):        # 2 * a
        return self * other

    def __rsub__(self, other):        # 2 - a
        return (-self) + other

    def __rtruediv__(self, other):    # 2 / a
        return self ** -1 * other

    def backward(self):
        # backward() is the magic that makes autograd work. It starts at the end of the graph
        # and works backwards to compute all the gradients.
        topo, visited = [], set()
        def build(v):
            if v not in visited:
                visited.add(v)
                for child in v._prev:
                    build(child)
                topo.append(v)
        build(self)
        # 2. Seed: the output changes one-for-one with itself.
        self.grad = 1.0
        # 3. Walk backwards so every Value has collected ALL its grad before passing it on.
        for v in reversed(topo):
            v._backward()

if __name__ == "__main__":
    # 1e-6 = 0.000001, one millionth.
    def check(name,got,want,tol=1e-6):
        if(abs(got-want) < tol):
            print(f"✅ {name} = {got}")
        else:
            print(f"❌ {name} = {got}, want {want}")

    a, b, c = Value(2.0), Value(-3.0), Value(10.0)
    d = a * b + c
    d.backward()
    check("d", d.data, 4.0)
    check("a.grad", a.grad, -3.0)
    check("b.grad", b.grad, 2.0)
    check("c.grad", c.grad, 1.0)
    print("Test 1  d = a*b + c        OK   grads:", a.grad, b.grad, c.grad)

    a = Value(2.9)
    b = a.exp().log()
    b.backward()
    check("b",b.data,2.9)
    check("a.grad",a.grad,1.0)
    print("Test 3  b = log(exp(a))    OK   a.grad:", a.grad)

    #one neuron, o = tanh(x1*w1 + x2*w2 + bias)
    x1, x2 = Value(2.0), Value(0.0)
    w1, w2 = Value(-3.0), Value(1.0)
    bias = Value(6.8813735870195432)
    o = (x1 * w1 + x2 * w2 + bias).tanh()
    o = (x1 * w1 + x2 * w2 + bias).tanh()
    o.backward()
    check("o", o.data, 1 / math.sqrt(2))
    check("w1.grad", w1.grad, 1.0)
    check("x1.grad", x1.grad, -1.5)
    check("w2.grad", w2.grad, 0.0)
    check("x2.grad", x2.grad, 0.5)
    check("bias.grad", bias.grad, 0.5)
    print(f"neuron             OK   o = {o.data:.4f}, "
          f"w1 {w1.grad:.4f}, x1 {x1.grad:.4f}, w2 {w2.grad:.4f}, x2 {x2.grad:.4f}, bias {bias.grad:.4f}")