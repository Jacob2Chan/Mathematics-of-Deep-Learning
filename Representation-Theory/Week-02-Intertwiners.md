# 第 2 周：交织算子与群卷积
交织算子 $A:V\to W$ 满足 $A\rho_V(g)=\rho_W(g)A$。
## 习题
对有限 $G$-集合 $X,Y$，证明 $\dim\operatorname{Hom}_G(\mathbb R^X,\mathbb R^Y)=|(Y\times X)/G|$。
## 解答
写 $Af(y)=\sum_x K(y,x)f(x)$。代入交织条件并比较系数，得到 $K(gy,gx)=K(y,x)$。故核函数在每个对角作用轨道上取独立常数，轨道指示函数构成基。
## 网络联系
正则作用下 $K(y,x)=k(y^{-1}x)$，得到群相关层。