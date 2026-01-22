import numpy as np
import math

# -------------------------
# 多项式评估（普通明文版本）
# -------------------------
def evaluate_polynomial_plain(x, coeffs):
    """
    coeffs[0] + coeffs[1] x + coeffs[2] x^2 + ...
    x 可以是标量或 np.ndarray
    """
    res = np.zeros_like(x, dtype=float)
    power = np.ones_like(x, dtype=float)

    for c in coeffs:
        res += c * power
        power *= x
    return res


# -------------------------
# sign(x) 的明文近似版本
# -------------------------
def sign_plain(x):
    p71 = [
        3.60471572275560e-36,
        7.30445164958251,
        -5.05471704202722e-35,
        -34.6825871108659,
        1.16564665409095e-34,
        5.98596518298826,
        -6.54298492839531e-35,
        -3.18755225906466,
    ]

    p72 = [
        -9.46491402344260e-49,
        2.40085652217597,
        6.41744632725342e-48,
        -2.63125454261783,
        -7.25338564676814e-48,
        1.54912674773593,
        2.06916466421812e-48,
        -0.331172956504304,
    ]

    # y = p71(x)
    y = evaluate_polynomial_plain(x, p71)

    # return p72(y)
    return evaluate_polynomial_plain(y, p72)


# -------------------------
# fhe_max(a, b) 的明文版本
# -------------------------
def fhe_max_plain(a, b):
    """
    明文版: max(a, b) = 0.5 * (a + b + (a - b)*sign(a - b))
    输入可以是标量或向量
    """
    subtracted = a - b
    # sub_sign = sign_plain(subtracted)
    sub_sign = np.sign(subtracted)
    return 0.5 * (a + b + subtracted * sub_sign)


def fhe_max_tree_plain(values):
    """
    稳健的树状 reduce-max（明文模拟 FHE 的树状归约）。
    - values: 1D iterable or numpy array
    - 返回单个标量（最大值的近似），使用 fhe_max_plain 做两两比较
    处理奇数长度：把最后一个元素直接带到下一层（carry-over）。
    """
    vals = np.array(values, dtype=float).copy()

    # 处理空输入
    if vals.size == 0:
        raise ValueError("fhe_max_tree_plain received empty input")

    # 迭代归约直到只剩下一个值
    while vals.size > 1:
        n = vals.size

        # 如果是偶数个，直接两两配对
        if n % 2 == 0:
            # reshape -> (n/2, 2)
            pairs = vals.reshape(-1, 2)
            reduced = np.array([fhe_max_plain(a, b) for a, b in pairs])
            vals = reduced
        else:
            # 奇数个：把前 n-1 个两两配对，最后一个 carry 到下一层
            pairs = vals[:-1].reshape(-1, 2)   # safe because n-1 is even
            reduced = np.array([fhe_max_plain(a, b) for a, b in pairs])
            # append the last carry element
            vals = np.concatenate((reduced, vals[-1:].astype(float)))

    return float(vals[0])


def evaluate_polynomial_stockmeyer_plain(p, x):
    """ 明文 Stockmeyer 多项式求值 """

    degree = len(p) - 1

    # 预计算幂
    x1 = x
    x2 = x * x
    x3 = x * x2
    x4 = x2 * x2
    x8 = x4 * x4
    x16 = x8 * x8

    def eval_baby(coeffs):
        L = len(coeffs)
        if L == 1:
            return coeffs[0]
        out = coeffs[0] + coeffs[1] * x1
        if L >= 3:
            out += coeffs[2] * x2
        if L >= 4:
            out += coeffs[3] * x3
        return out

    # Stockmeyer 分类
    if len(p) > 16:
        sub = np.split(p, len(p)//4)
        baby = [eval_baby(sp) for sp in sub]

        gs1 = []
        for i in range(0, len(baby), 2):
            if i + 1 < len(baby):
                gs1.append(baby[i] + baby[i+1] * x4)
            else:
                gs1.append(baby[i])

        gs2 = []
        for i in range(0, len(gs1), 2):
            if i + 1 < len(gs1):
                gs2.append(gs1[i] + gs1[i+1] * x8)
            else:
                gs2.append(gs1[i])

        return gs2[0] + gs2[1] * x16

    elif len(p) == 16:
        sub = np.split(p, 4)
        baby = [eval_baby(sp) for sp in sub]

        gs1 = [
            baby[0] + baby[1] * x4,
            baby[2] + baby[3] * x4
        ]
        return gs1[0] + gs1[1] * x8

    else:
        # fallback: 普通多项式
        y = 0
        for i, c in enumerate(p):
            y += c * (x ** i)
        return y

    
def exp_approx_plain(x, n=2**8):
    # scale x
    x_scaled = x / n

    # p = [1,1,...,1] 共16阶
    p = np.ones(16)

    # 通过 Stockmeyer 多项式逼近 exp(x/n)
    exp_x = evaluate_polynomial_stockmeyer_plain(p, x_scaled)

    # 重复平方提升到 exp(x)
    for _ in range(int(np.log2(n))):
        exp_x = exp_x * exp_x

    return exp_x


def inverse_approx_plain(x, iter=4):
    """
    近似 1/x，通过迭代方法模拟 he_inverse
    """
    y = -(x - 1)
    result = y + 1  # = 1 + y
    for _ in range(iter):
        y = y * y
        result = result * (1 + y)
    return result


def softmax_approx_plain(values, n=2**8):
    """
    明文版 Softmax 近似
    values: 一维向量
    """

    slide = len(values)
    vals = values.copy()

    # 1. exp(x) 近似
    for i in range(slide):
        vals[i] = exp_approx_plain(vals[i], n=n)

    # 2. 求 sum(exp)
    s = np.sum(vals)
    # print(f"Sum of exp values (plain): {s}")
    # print(f"Expected sum of exp values: {np.sum(np.exp(values))}")

    # 3. 倍数常数缩放 
    s = s / 6.0

    # 4. 求 1/s（近似）
    inv_s = inverse_approx_plain(s)
    
    # 5. 再缩放 1/6
    inv_s = inv_s / 6.0

    # print(f"Inverse of sum (plain): {inv_s}")
    # print(f"Expected inverse of sum: {1.0 / np.sum(np.exp(values))}")

    # 6. 输出 softmax = exp / sum
    output = np.array([v * inv_s for v in vals])
    return output


if __name__ == "__main__":
    # 测试 sign_plain
    test_x = np.array([-0.09, 0.10, 0.13, 0.24, 0.32, -0.43, -0.54, 0.68])
    sign_vals = sign_plain(test_x)
    print(f"Sign values (plain): {sign_vals}")
    print(f"Expected sign values: {np.sign(test_x)}")

    # 测试 fhe_max_tree_plain
    test_vals = np.array([0.09, 0.35, 0.22, 0.48, 0.19])
    max_val = fhe_max_tree_plain(test_vals)
    print(f"Max value (plain): {max_val}")
    print(f"Expected max value: {np.max(test_vals)}")

    # 测试 softmax_approx_plain
    logits = np.array([1.0, 2.0, 3.0])
    softmax_vals = softmax_approx_plain(logits)
    print(f"Softmax values (plain): {softmax_vals}")
    print(f"Expected softmax values: {np.exp(logits) / np.sum(np.exp(logits))}")

