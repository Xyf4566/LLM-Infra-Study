# 第七章 GPU 与性能分析

## 7.1 怎样判断一次训练 step 慢在哪里？

沿用每次更新 **4,000 个有效 token** 的例子。现在有两个优化提议：把 CPU 准备下一批数据的时间减半，或者把 GPU 反向传播的时间缩短三分之一。哪个能让训练更快？光看这两个百分比选不出来，要看**下一步更新究竟在等谁**。

假设预热后的时间线如下。这些是用于推理的示例数值，本节没有实测 GPU。GPU 上四段工作串行，CPU 可以在 GPU 处理当前批次时预取下一批。

| 执行位置 | 工作 | 耗时 |
|---|---|---:|
| GPU 时间线 | 当前批次从主机复制到设备 | 4 ms |
| GPU 时间线 | 前向 | 16 ms |
| GPU 时间线 | 反向 | 24 ms |
| GPU 时间线 | 优化器更新 | 6 ms |
| CPU，与上述工作重叠 | 准备下一批 | 18 ms |

**先读关键路径，再算吞吐。** GPU 完成一次更新需要 $4+16+24+6=50$ ms。下一批数据在第 18 ms 就已就绪，到第 50 ms 可以直接开始下一轮。稳定运行时，相邻两次更新完成的间隔是 $\max(50,18)=50$ ms，有效吞吐是 $4{,}000/0.050=80{,}000$ token/s。若把 profiler 中所有时长相加得到 68 ms，就把重叠的 18 ms 数了两次。

现在能在动手前预测收益了。CPU 准备从 18 ms 降到 9 ms，数据只是更早等在那里，更新间隔仍为 50 ms。反向从 24 ms 降到 16 ms，GPU 路径缩短到 42 ms，吞吐升到约 **95,238 token/s**。反向本身加速了 1.5 倍，端到端只加速了 $50/42\approx1.19$ 倍。这个结论依赖表里的重叠关系；若时间线上出现 GPU 空档，就要查空档结束时究竟是哪份数据或哪个操作刚刚就绪。

**真实训练中怎么测这两个数？** 固定模型、精度、序列长度和每步有效 token 数，先预热，再从取数到优化器更新连续计时多步。GPU 异步执行，CPU 从函数返回时，设备可能还在算。测端到端墙钟时间时，在整个测量窗口的开头和结尾同步设备；每个算子后都同步会破坏原有重叠。用窗口内有效 token 总数除以墙钟时间得到吞吐，再用一段短 profiler 时间线查找等待、复制和算子。改完后用同一计时口径复测。[PyTorch 官方文档：异步执行与计时](https://docs.pytorch.org/docs/main/notes/cuda.html#asynchronous-execution)

**同时看显存峰值，才能决定下一步怎么改。** 例如想把微批次加倍、累积次数减半，保持每次更新仍处理 4,000 个 token。较大的矩阵乘法可能提高 GPU 利用率，但一次前向需要为反向保留更多激活。应比较两次运行的**有效 token/s 和峰值显存**：预热后重置峰值统计，跑完整更新，再读 `max_memory_allocated()`。只在 step 末尾读取当前占用，可能错过反向过程中激活与梯度同时存活的峰值。若峰值主要来自激活，可以考虑重计算，以额外前向计算换空间；若时间线显示 GPU 正在等数据，优先改数据供给才可能缩短那个空档。[PyTorch 官方文档：显存统计](https://docs.pytorch.org/docs/main/notes/cuda.html#memory-management)

## 7.2 GPU 计时：同一批矩阵乘法，为什么有三个耗时？

假设我们准备优化上一节的前向投影 $Y=XW$。在 Python 里用计时器包住 100 次矩阵乘法，循环只花了 2 ms。能不能把 2 ms 除以 100，就说一次矩阵乘法耗时 20 μs？

先看 GPU 的工作方式。CPU 把矩阵乘法提交到 CUDA 流（stream），同一条流中的操作按顺序执行。**CPU 可以在 GPU 算完第一项之前，就继续提交第二项。** 因此，Python 跑到循环末尾和 GPU 写完最后一个结果，是两个不同的时刻。[PyTorch 官方文档：异步执行与 CUDA 流](https://docs.pytorch.org/docs/main/notes/cuda.html#asynchronous-execution)

**把三个读数放在同一条时间线上。** 假设输入和输出都已在显存中，经过预热后得到以下示例时间戳。

| 时刻 | CPU | GPU |
|---|---|---|
| 0 ms | 开始计时，提交工作 | 此前的工作已完成 |
| 0.2 ms | 继续提交 | 执行到起始 Event |
| 2.0 ms | 结束提交，开始等待 | 仍有矩阵乘法在执行 |
| 20.2 ms | 等待同步返回 | 执行到结束 Event |
| 20.5 ms | 同步返回，停止计时 | 这批结果已就绪 |

- **CPU 提交窗口为 2 ms**，包含 Python 循环、调用框架和提交工作所花的时间。队列拥塞时，这段时间也可能包含等待。
- **CUDA Event 间隔为 20 ms**，平均每次 0.20 ms。Event 像放在流里的两个时间标记，GPU 执行到标记时记录时间。若中间 GPU 曾等 CPU 提交后续工作，这段空档也会落在两个标记之间。
- **同步墙钟时间为 20.5 ms**，从主机开始提交到确认结果就绪。前面的 2 ms 和设备执行有重叠，不能把它们再相加。

**在 PyTorch 中，三个读数可以来自同一次运行。** 下面用两个 $2048\times2048$ 的 FP16 矩阵，提前分配输出，预热 10 次，再连续测 100 次。设备使用当前单张 CUDA GPU，所有操作在同一条流上。

```python
from time import perf_counter
import torch

torch.manual_seed(7)
x = torch.randn(2048, 2048, device="cuda", dtype=torch.float16)
w = torch.randn_like(x)
y = torch.empty_like(x)
start = torch.cuda.Event(enable_timing=True)
end = torch.cuda.Event(enable_timing=True)

start.record()
for _ in range(10):
    torch.mm(x, w, out=y)
end.record()
torch.cuda.synchronize()

t0 = perf_counter()
start.record()
for _ in range(100):
    torch.mm(x, w, out=y)
end.record()
t1 = perf_counter()
torch.cuda.synchronize()
t2 = perf_counter()

print("CPU 提交窗口 (ms)", (t1 - t0) * 1000)
print("CUDA Event 间隔 (ms)", start.elapsed_time(end))
print("同步墙钟时间 (ms)", (t2 - t0) * 1000)
```

第一次同步把预热工作排除在计时窗口外，第二次同步保证读取结果时这批操作已经完成。若把同步放进循环，每次都要等上一项做完才能提交下一项，测到的就会包含 100 次主机等待和重新提交的开销。

**用哪个读数判断优化有效？** 比较同一条流上两种投影实现，可以先核对输出误差，再比较多轮 Event 间隔。要回答“训练每秒多处理了多少有效 token”，则要把计时窗口扩到连续多个完整 step，包含取数、复制、前向、反向和更新，用有效 token 总数除以同步墙钟时间。上节方案 A 恰好说明了为什么这两个结果可能不同：即使 GPU 上的反向确实更快，下一批数据仍要等到第 60 ms 才就绪。
