import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

## Importar as funções implementadas nos outros arquivos
from zeros import *
from sistemas import *
from molas import *

#############################################
## IMPORTANTE: digite aqui seu número USP! ##
#############################################
nusp = 15637036

if __name__ == "__main__":

    ########################################################################################
    ## Tarefas
    ########################################################################################
    
    ########################################################################################
    ## 1: Dicotomia para f(x) = 0.25 * x^2 (3-x) - alpha
    
    ## Precisão desejada
    eps = 1e-10
    
    ## Intervalo inicial
    a = 0.
    b = 1.
    
    ## Numero maximo de iteracoes
    nitermax = 1000
    
    ## Definicao da funcao cuja raiz se deseja aproximar
    def falpha(x, alpha): return .25 * x * x * (3 - x) - alpha
    
    ## Definicao do parametro alpha
    alpha = (nusp % 100) / 100.
    if alpha == 0:
        alpha = 0.25
    
    # redefinimos f, para este alpha
    def f(x): return falpha(x,alpha)
    
    ## Executar o método da dicotomia]
    print(f"\n ----------------------- \n")
    print(f"Vamos aqui encontrar o zero de f(x) = x^2 . (3-x)/4 - alpha por Dicotomia \n")
    yDic, yDic_all = metodo_dicotomia(f, a, b, eps, nitermax, verb=0)
    
    ## Impressão dos resultados
    print(f"Aproximação obtida: {yDic}")
    print(f"Número de iterações realizadas: {len(yDic_all)}")
    print(f"Valor de f na raiz encontrada: {f(yDic)}")
    
    print("\n\n\n\n")
    ########################################################################################
    ## 2.1: Newton para f(x) = 0.25 * x^2 (3-x) - alpha
    
    ## Precisão desejada
    eps = 1e-10
    
    ## Chute inicial
    x0 = 1.
    
    ## Numero maximo de iteracoes
    nitermax = 1000

    ## Definição da derivada da função
    def df(x): return 0.25 * (6*x - 3*x**2)

    ## Execução do método de Newton
    print(f"\n ----------------------- \n")
    print(f"Vamos aqui encontrar o zero de f(x) = x^2 . (3-x)/4 - alpha por Newton \n")
    yNewton, yNewton_all = metodo_Newton(f, df, x0, eps, nitermax, verb=0)
    
    ## Impressão dos resultados
    print(f"Aproximação obtida: {yNewton}")
    print(f"Número de iterações realizadas: {len(yNewton_all)}")
    print(f"Valor de f na raiz encontrada: {f(yNewton)}")
    
    print("\n\n\n\n")
    ########################################################################################
    ## 2.2: Newton à função f de R^2 em R^2, dada por
    ## f(x1,x2) = (f1(x1,x2), f2(x1,x2))
    ## com f1(x1,x2) = x1**2 + x2**2 - 1
    ##     f2(x1,x2) = 5*x1**2 + 21*x2**2 - 9
    
    ## Precisão desejada
    eps = 1e-10
    
    ## Chute inicial
    x0 = np.array([1., 1.])
    
    ## Numero maximo de iteracoes
    nitermax = 1000
    
    ## Definição da função cuja raiz se deseja aproximar
    def F(x): return np.array([x[0]**2 + x[1]**2 - 1., 5.*x[0]**2 + 21.*x[1]**2 - 9.])
    
    ## Definição da derivada da função (matriz Jacobiana)
    def dFdx(x): return np.array([[ 2*x[0], 2*x[1] ],[10*x[0], 42*x[1]]])
    
    ## Execução do método de Newton
    print(f"\n ----------------------- \n")
    print(f"Vamos aqui encontrar o zero de f(x) = (x1**2 + x2**2 - 1, 5*x1**2 + 21*x2**2 - 9)^T, por Newton \n")
    yNewton, yNewton_all = metodo_Newton(F, dFdx, x0, eps, nitermax, verb=0) 
    
    ## Impressão dos resultados
    print(f"Aproximação obtida: {yNewton}")
    print(f"Número de iterações realizadas: {len(yNewton_all)}")
    print(f"Valor de f na raiz encontrada: {F(yNewton)}")
    
    print("\n\n\n")
    ########################################################################################
    ## 3: Problemas das molas
    
    print(f"\n ----------------------- \n")
    print(f"Vamos aqui tratar do problema das molas \n")
    
    N = 10 # numero de particulas
    k = 1  # rigidez
    L = 1  # tamanho do "vão"
    
    l0 = np.array( [ 0.5  *L/(N+1) for i in range(N+1)] )
    
    ########################################################################################
    ## 3.1: Vamos testar a implementacao da decomp. de Crout para A, onde A é tridiagonal
    # Para isto, vamos resolver o sistema linear, impondo:
    alpha = 0; # problema LINEAR!!!
    
    print(f"\n ----------------------- \n")
    print(f"Primeiramente, vamos tratar do caso linear (alpha=0) \n")
    
    # a partir de um "chute" inicial
    x0 = np.array( [ (i+1 - 0.45*((-1)**i))*L/(N+1) for i in range(N)  ] )
    
    # vamos resolver, A . dx = F
    # Como o sistema é linear, o método de Newton converge em uma iteração
    Fx  = FMola(x0,l0,L,k,alpha)                            ## F calculada em x0
    Jac = dFMoladx(x0,l0,L,k,alpha)                        ## Jacobiana de F calculada em x0
    dx  = SistemaTridiagonal(Jac,-Fx,verb=0)
    x   = x0 - dx #[x0[i] - dx[i] for i in range(len(x0))]
    
    print(f"Aproximação obtida: {x}")
    print(f"Valor de f na raiz encontrada: {FMola(x,l0,L,k,alpha)}")
    
    ########################################################################################
    ## 3.2: Vamos resolver o sistema nao-linear, no caso de molas idênticas
    alpha = 1   ## alpha != 0 --> problema não linear
    
    print(f"\n ----------------------- \n")
    print(f"Em seguida, do problema não-linear (alpha>0) \n")
    
    ## Cálculo das forças e da primeira derivada
    def FF(x): return FMola(x,l0,L,k,alpha)
    def dFFdx(x): return dFMoladx(x,l0,L,k,alpha)
        
    print(f"\n ----------------------- \n")
    print(f"Vamos aqui encontrar a posição de equilibrio das molas por Newton \n")
    x, x_all = metodo_Newton(FF,dFFdx, x0, eps, nitermax, verb=0)
    
    print(f"Aproximação obtida: {x}")
    print(f"Número de iterações realizadas: {len(x_all)}")
    print(f"Valor de f na raiz encontrada: {FF(x)}")
    
    ## Solução exata
    xex = np.array( [ i*L/(N+1) for i in range(1,N+1)] )
    
    # Erro em relação à solução exata
    erro= [ np.linalg.norm( [x_all[i] - xex for j in range(0,N)] ) for i in range(0,len(x_all)) ]
    
    ## Vetor contendo os números de iterações
    it  = [i for i in range(0,len(x_all))]
    
    ## Plotagem da solução
    # Criação da figura
    fig = plt.figure(figsize=(15,5))
    gs  = GridSpec(1, 1, figure=fig)
    ax1 = fig.add_subplot(gs[0, 0])
    
    # Plotagem das posições ao longo das iterações do método de Newton
    for i in range(0,len(x_all)):
      for j in range(N):
        ax1.scatter(x_all[i][j], i,marker='o',s=50,color="C"+str(j))
    ax1.set_xlim([-0.1, L+0.1])
    
    # Plotagem da solução exata
    ax1.vlines(xex,0,len(x_all),linestyle="dashed",label="sol. exata")

    # Nome dos eixos e título
    ax1.set_xlabel('x')
    ax1.set_ylabel('iter')
    ax1.set_title('posição das partículas')
    ax1.legend()
    
    ## Plotagem dos erros
    # Criação da figura
    fig = plt.figure(figsize=(15,5))
    gs  = GridSpec(1, 3, figure=fig)
    
    # Plotagem do erro ao longo das iterações, em escala logarítmica
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.set_ylabel('iter')
    ax1.set_xlabel('$|x_n - x^*|$')
    ax1.semilogx(erro, it )
    ax1.scatter(erro, it ,marker='o',s=20,color="blue")
    
    # Plotagem de |e_{k+1}|/|e_k|
    ax2 = fig.add_subplot(gs[0, 1])
    er1 = [erro[i+1]/erro[i]       for i in range(0,len(x_all)-1)]
    er2 = [erro[i+1]/(erro[i]**2.) for i in range(0,len(x_all)-1)]
    ax2.set_xlabel('$|x_{n+1} - x^*| / |x_{n} - x^*|$')
    ax2.semilogx(er1, it[0:len(it)-1] )
    ax2.scatter(er1, it[0:len(it)-1] ,marker='o',s=20,color="blue")
    
    # Plotagem de |e_{k+1}|/|e_k^2|
    ax3 = fig.add_subplot(gs[0, 2])
    ax3.set_xlabel('$|x_{n+1} - x^*| / |x_{n} - x^*|^2$')
    ax3.plot(er2[0:len(it)-2], it[0:len(it)-2] )
    ax3.scatter(er2[0:len(it)-2], it[0:len(it)-2] ,marker='o',s=20,color="blue")
    
    print("\n\n\n")
    ########################################################################################
    ## 3.3: Vamos resolver o sistema nao-linear, no caso de molas de comprimentos característicos variados
    
    print(f"\n ----------------------- \n")
    print(f"Vamos aqui encontrar a posição de equilibrio das molas por Newton, para molas não-idênticas \n")
    
    ## Chute inicial
    l0 = np.array( [ (0.5+0.3*((-1.)**i))  *L/(N+1) for i in range(N+1)] )
    
    ## Execução do método de Newton
    x, x_all = metodo_Newton(FF,dFFdx, x0, eps, nitermax, verb=0)
    
    print(f"Aproximação obtida: {x}")
    print(f"Número de iterações realizadas: {len(x_all)}")
    print(f"Valor de f na raiz encontrada: {FF(x)}")
    
    ## Plotagem das posições ao longo das iterações do método de Newton
    # Criação da figura
    fig = plt.figure(figsize=(15,5))
    gs  = GridSpec(1, 1, figure=fig)
    ax1 = fig.add_subplot(gs[0, 0])

    # Plotagem das posições
    for i in range(0,len(x_all)):
      for j in range(N):
        ax1.scatter(x_all[i][j], i,marker='o',s=50,color="C"+str(j))
    ax1.set_xlim([-0.1, L+0.1])

    # Nome dos eixos e título
    ax1.set_xlabel('x')
    ax1.set_ylabel('iter')
    ax1.set_title('posição das partículas (molas não-idênticas)')