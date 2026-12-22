# 第 1 周：群作用与置换表示
设 $G$ 作用于有限集合 $X$，令 $V=\operatorname{Fun}(X,\mathbb R)$。定义
$$
(\rho(g)f)(x)=f(g^{-1}x).
$$
## 习题
证明 $\rho$ 是表示，并证明共享逐点激活 $\sigma$ 等变。
## 解答
$\rho(g)\rho(h)f(x)=f(h^{-1}g^{-1}x)=\rho(gh)f(x)$，且单位元作用为恒等。逐点激活满足 $\sigma(\rho(g)f)(x)=\sigma(f(g^{-1}x))=(\rho(g)\sigma(f))(x)$。
## 网络联系
置换表示允许共享逐点非线性；一般不可约表示则不一定允许。