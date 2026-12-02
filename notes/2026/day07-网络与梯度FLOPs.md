# CS336 第 7 天：网络与梯度 FLOPs

建议用时：约 25 分钟阅读，留 5 分钟做文末自测。

材料来源：Stanford CS336 Spring 2026 官方讲义 [`lecture_02.py`](https://github.com/stanford-cs336/lectures/blob/main/lecture_02.py) 中的 `deep_network()`、`gradients_basics()` 和 `gradients_flops()`。昨天用算术强度和屋顶线说明了，为什么 MFU 往往到不了 1。今天按讲义 `main()` 的调用顺序，进入训练时的显存和计算记账：先看一个多层网络长什么样、参数怎么数，再看反向传播如何求出梯度，最后把前向和反向的 FLOPs 加起来，得到第 4 天草稿纸上用过的那个 6。课程总入口：[cs336.stanford.edu](https://cs336.stanford.edu/)。

今天会用到讲义仓库里的一张深度网络示意图。介绍网络和数梯度 FLOPs 时，都会用到它。

---

## 先把今天放回主线

昨天还停留在单次运算：ReLU、矩阵乘法、屋顶线。今天把镜头转到一次训练里真正会出现的网络。

有个小细节要先说清：`gradients_basics()` 和 `gradients_flops()` 在文件里写在 `deep_network()` 前面，但 `main()` 先调用的是 `deep_network()`。今天按授课顺序走，不按函数在文件里出现的先后。

讲义希望你带走的，还是那三类：

- **Mechanics**：用 PyTorch 定义一个多层网络；`requires_grad` 和 `backward()` 如何给出梯度；反向传播里那两次矩阵乘法怎么数 FLOPs。
- **Mindset**：训练步也要做 resource accounting，不能只记前向。
- **Intuitions**：反向大约是前向的 2 倍；一步训练（前向加反向）大约是 \(6 \times\)（数据点数）\(\times\)（参数量）个 FLOPs。这对 MLP 成立，对短上下文的 Transformer 也是一个好的近似。

## 1. 先看一个多层网络

先看这张图。

![L 层、宽为 D 的深度网络：线性层与 ReLU 交替，激活形状为 B×D](https://raw.githubusercontent.com/stanford-cs336/lectures/main/images/deep-network.png)

*官方讲义图：绿色竖条是激活，形状为 \(B \times D\)；紫色方块是线性层的权重，形状为 \(D \times D\)；两者中间插入 ReLU。从左侧 input 走到右侧 output，一共经过 3 个线性层，也就是 \(L = 3\)。*

讲义先让你考虑这样一个深度网络：共有 \(L\) 层，输入、中间激活和输出都是 \(D\) 维。代码里先用一个很小的例子：\(D = 8\)，\(L = 3\)。

一个基本块是线性变换后接 ReLU：

```python
class Block(nn.Module):
    """Simple block that applies a linear transformation followed by a ReLU nonlinearity."""
    def __init__(self, dim: int):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(dim, dim) / math.sqrt(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x @ self.weight  # Linear
        x = F.relu(x)        # Activation
        return x
```

注意这里只有一个 `weight`，没有偏置（bias）。因此每一层的参数量正好是 \(D \times D\)。权重写成 `randn / sqrt(dim)`，是按宽度做了缩放；今天先不必深究这种初始化本身。

整个网络就是把 \(L\) 个这样的块依次接起来：

```python
class DeepNetwork(nn.Module):
    """Map `dim`-vector to a `dim`-vector."""
    def __init__(self, dim: int, num_layers: int):
        super().__init__()
        self.layers = nn.ModuleList([Block(dim) for i in range(num_layers)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for layer in self.layers:
            x = layer(x)
        return x
```

参数量因此就是

$$
\text{num\_parameters} = (D \times D) \times L = 8 \times 8 \times 3 = 192
$$

讲义用 `get_num_parameters(model)` 来数，它就是把所有 `model.parameters()` 里的元素个数加起来，并断言这个数等于 \((D \times D) \times L\)。

再拿一个批次跑一遍前向：

```python
B = 4  # Batch size
x = torch.randn(B, D, device=cuda_if_available())
y = model(x)
```

输入 `x` 的形状是 \((B, D) = (4, 8)\)，输出 `y` 也是 \((4, 8)\)：每一层都把一个 \(D\) 维向量变成另一个 \(D\) 维向量，只是中间穿插了 ReLU。

## 2. 先用一个小例子看梯度

到目前为止，我们都是在构造张量、再让它们经过运算，也就是只做了前向。现在要开始算梯度，也就是反向。

讲义先用一个极简的线性模型：

$$
y = \frac{1}{2}(x \cdot w - 5)^2
$$

这里的 \(y\) 就是损失。讲义写成 `x * w` 的地方，代码里对应的是点积 `x @ w`：

```python
# Forward pass: compute loss
x = torch.tensor([1., 2, 3])
w = torch.tensor([1., 1, 1], requires_grad=True)  # Want gradient
pred_y = x @ w
loss = 0.5 * (pred_y - 5).pow(2)

# Backward pass: compute gradients
loss.backward()
assert torch.equal(w.grad, torch.tensor([1, 2, 3]))
```

把数字代进去：\(\mathrm{pred\_y} = 1 + 2 + 3 = 6\)，于是 \(\mathrm{loss} = 0.5 \times (6 - 5)^2 = 0.5\)。

对 \(w\) 求导：\(\partial \mathrm{loss} / \partial w = (x \cdot w - 5) \cdot x = (6 - 5) \cdot [1, 2, 3] = [1, 2, 3]\)。这和 `w.grad` 完全一致。

关键的机制只有两处：给想求梯度的张量加上 `requires_grad=True`，再对最终的标量损失调用 `backward()`。PyTorch 会沿计算图反向传播，把梯度写进 `w.grad`。今天先建立这个感觉；下一步是给这样一次反向数一数 FLOPs。

## 3. 给梯度数 FLOPs

还是那张深度网络的图。不过这一段，讲义用的是一个更简化的模型：两层线性网络。下面数 FLOPs 时，只计这些线性层。

```python
B = 1024  # Number of points
D = 256   # Dimension

x = torch.ones(B, D, device=cuda_if_available())
w1 = torch.randn(D, D, device=cuda_if_available(), requires_grad=True)
w2 = torch.randn(D, D, device=cuda_if_available(), requires_grad=True)

# Forward pass
h1 = einsum(x, w1, "batch in, in out -> batch out")  # x @ w1
h2 = einsum(h1, w2, "batch in, in out -> batch out")  # h1 @ w2
loss = (h2.mean() - 0)**2  # Regress everything to 0 (arbitrary)

# Backward pass
h1.retain_grad()  # For debugging
h2.retain_grad()  # For debugging
loss.backward()
```

`retain_grad()` 是为了调试：默认情况下，中间激活的梯度用完就释放，加上它才能把 `h1.grad`、`h2.grad` 留在手里，去核对后面手写的公式。损失把输出的均值回归到 0，只是一个任意选择，不改变我们数 FLOPs 的方式。

### 先盯住第二层

看第二层：\(h_2 = h_1 @ w_2\)。\(h_1\) 的形状是 \((B, D)\)，\(w_2\) 的形状是 \((D, D)\)。

前向的 FLOPs，你在第 5 天已经数过：形状 \((B, D)\) 与 \((D, D)\) 的矩阵乘法是 \(2BD^{2}\) 次运算。

```python
num_forward_flops = 2 * B * D * D
```

对 \(B = 1024\)、\(D = 256\)，这就是 \(2 \times 1024 \times 256 \times 256 = 134217728\) 个 FLOPs。

反向要算的是：

- `h1.grad` = \(\mathrm{d}\,\text{loss} / \mathrm{d}\,h_1\)
- `w2.grad` = \(\mathrm{d}\,\text{loss} / \mathrm{d}\,w_2\)

写成第 5 天用过的 einops，就是两次矩阵乘法：

```python
h1_grad = einsum(h2.grad, w2, "batch out, in out -> batch in")
assert torch.allclose(h1.grad, h1_grad)

w2_grad = einsum(h2.grad, h1, "batch out, batch in -> in out")
assert torch.allclose(w2.grad, w2_grad)

num_backward_flops = (2 * B * D * D) + (2 * B * D * D)
```

第一次把 `out` 维对上并加总，相当于用 \(w_2\) 把梯度从 \(h_2\) 传回 \(h_1\)；第二次把 `batch` 维对上并加总，得到对权重 \(w_2\) 的梯度。每一次都是 \(2BD^{2}\) 个 FLOPs，加起来就是 \(4BD^{2}\)，也就是 \(268435456\)。

所以讲义说：反向传播的代价是前向的 2 倍。

### 再看所有层

上面只写了 \(w_2\)，同样的计数要对网络里所有参数再做一遍。

合在一起：

- 前向：\(2 \times\)（数据点数）\(\times\)（参数量）个 FLOPs
- 反向：\(4 \times\)（数据点数）\(\times\)（参数量）个 FLOPs
- 合计：\(6 \times\)（数据点数）\(\times\)（参数量）个 FLOPs

为什么前向是 \(2 \times\)（数据点数）\(\times\)（参数量）？因为每一层的参数量是 \(D \times D\)，而这一层的前向矩阵乘法正好是 \(2 \times B \times D \times D\)，也就是 \(2 \times B \times\)（这一层的参数量）。把各层加起来，就是 \(2 \times B \times\)（总参数量）。反向既要算对激活的梯度，也要算对权重的梯度，于是再乘 2，变成 4；前向加反向就是 6。

这个 6，就是第 2 天、第 4 天写过的 \(C = 6ND\) 里的那个 6。那里的 \(N\) 是参数量，\(D\) 是 token 数（也就是这里的“数据点数”）。注意不要和今天网络宽度的 \(D\) 混在一起：同一字母，在那条总公式里指的是数据量。

讲义最后补了一句限定：这个计数是对多层感知机（MLP）来说的；不过对短上下文的 Transformer，它也是一个好的近似。更细的 Transformer 记账，讲义会放到后面再展开。

---

## 今天可以先停在这里

如果抓住了下面几条，今天就够了：

- `DeepNetwork` 由 \(L\) 个 `Block` 依次组成；每个 `Block` 是线性层加 ReLU，只有 \(D \times D\) 的权重、没有偏置，所以总参数量是 \((D \times D) \times L\)。
- 要求梯度，就给参数加上 `requires_grad=True`，再对标量损失调用 `backward()`。小例子里，\(w.\mathrm{grad} = [1, 2, 3]\)，和手算一致。
- 对一层 \(h_2 = h_1 @ w_2\)，前向是一次矩阵乘法（\(2BD^{2}\)），反向要算 \(h_1\) 和 \(w_2\) 两个梯度，各一次矩阵乘法，所以反向是前向的 2 倍。
- 一步训练（前向加反向）大约是 \(6 \times\)（数据点数）\(\times\)（参数量）个 FLOPs。这对 MLP 成立，对短上下文的 Transformer 也是好的近似。这就是之前 \(C = 6ND\) 里那个 6 的来历。

## 5 分钟自测

先不要往回翻，用自己的话写一写：

1. 在 `DeepNetwork` 里，为什么参数量是 \((D \times D) \times L\)？一个 `Block` 做了哪两步？当批次大小 \(B = 4\)、宽度 \(D = 8\) 时，输入和输出的形状分别是什么？
2. 在讲义的小例子里，\(x = [1, 2, 3]\)，\(w = [1, 1, 1]\)，损失是 \(\frac{1}{2}(x \cdot w - 5)^2\)。前向得到的 `pred_y` 和 `loss` 分别是多少？为什么 `w.grad` 正好等于 \([1, 2, 3]\)？
3. 对一层 \(h_2 = h_1 @ w_2\)，反向传播要计算哪两个梯度？为什么讲义说反向的 FLOPs 是前向的 2 倍？把所有层加在一起，一步训练（前向加反向）的 FLOPs 为什么是 \(6 \times\)（数据点数）\(\times\)（参数量）？讲义对 Transformer 做了怎样一句限定？

写完发给我，我们对照讲义对一下。讲义的下一段仍在同一份 [`lecture_02.py`](https://github.com/stanford-cs336/lectures/blob/main/lecture_02.py)，从 `optimizer()` 开始，会把优化器状态的显存，以及一步训练的计算量，接到今天这个 6 上。
