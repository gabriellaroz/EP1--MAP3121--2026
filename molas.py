import numpy as np

def F(l,l0,k,alpha):
    """
    Calcula a força em uma única mola.
    
    Entradas:
    - l : comprimento da mola
    - l0: comprimento da mola relaxada
    - k : coeficiente linear
    - alpha: coeficiente não-linear
    """
    return k*(l-l0) + alpha*(l-l0)**3

def dFdl(l,l0,k,alpha):
    """
    Calcula a derivada da força em uma única mola,
    em relação ao seu comprimento.
    
    Entradas:
    - l : comprimento da mola
    - l0: comprimento da mola relaxada
    - k : coeficiente linear
    - alpha: coeficiente não-linear
    """
    return k + 3*alpha*(l-l0)**2


def FMola(x,l0,L,k,alpha):
    """
    Calcula a força elástica de N molas...
    
    Entradas:
    - x (array de N floats): ...
    - l0 (array de N floats): comprimento em repouso de cada mola
    - L (float): tamanho do vão
    - k (float): constante elástica linear (mesmo valor para todas as molas)
    - alpha (float): constante elástica não-linear (mesmo valor para todas as molas)
    
    Saídas:
    - R (vetor de N floats): força elástica em cada mola
    """    
    
    N      = len(x)                           ## Número de partículas
    R      = np.zeros(N)                      ## vetor das forças, resíduo a ser minimizado
    
    if N==1:

        le = x[0] ## comprimento da mola a esquerda 
        ld = L - x[0] ## comprimento da mola a direita

        # neste caso, a força na partícula é dada pela diferença da força 
        # da mola a sua esquerda e a sua direita

        FE   = F(le,l0[0],k,alpha) ## força na mola a esquerda
        FD   = F(ld,l0[1],k,alpha) ## força na mola a direita
        R[0] = FE - FD;
    
    else:

        le = x[0] ## comprimento da mola a esquerda da primeira partícula
        ld = x[1] - x[0] ## comprimento da mola entre a primeira e a segunda partícula

        # vamos generalizar o raciocínio da condição N=1
        # Para a primeira massa (acoplada à parede esquerda)

        FE   = F(le,l0[0],k,alpha) 
        FD   = F(ld,l0[1],k,alpha) 
        R[0] = FE - FD;
        
        for i in range(1,N-1):

            le  = x[i] - x[i-1] 
            ld  = x[i+1] - x[i]

            # particulas nao ligadas as paredes
            # força na mola da esquerda
            FE   = F(le,l0[i],k,alpha) 
            
            # força na mola da direita
            FD   = F(ld,l0[i+1],k,alpha) 

            # forca total
            R[i] = FE - FD;
        
        # ultima particula
        # força na mola da esquerda
        le    = x[N-1] - x[N-2] 
        ld   = L - x[N-1] 

        FE     = F(le,l0[N-1],k,alpha) 
        FD     = F(ld,l0[N],k,alpha) 

        # forca total
        R[N-1] = FE - FD;

    return R;
    
def dFMoladx(x,l0,L,k,alpha):
    """
    Calcula a derivada da força elástica de N molas...
    
    Entradas:
    - x (array de N floats): ...
    - l0 (array de N floats): comprimento em repouso de cada mola
    - L (float): ...
    - k (float): constante elástica (mesmo valor para todas as molas)
    - alpha (float): ...
    
    Saídas:
    - J (matriz de NxN floats): matriz Jacobiana da força elástica em cada mola
    """    
    
    N = len(x)
    J = np.zeros([N,N])

    # variacao da primeira particula
    # com a sua propria posicao
    le = x[0]
    ld = x[1] - x[0]

    J[0,0]  = dFdl(le,l0[0],k,alpha) + dFdl(ld,l0[1],k,alpha) 

    # com a posicao da mola a sua direita
    J[0,1]  = -dFdl(ld,l0[1],k,alpha)

    for i in range(1,N-1):

        # variacao da ultima particula
        # com a posicao da mola a sua esquerda
        le = x[i] - x[i-1]
        ld = x[i+1] - x[i]

        # com a posicao da massa a sua esquerda
        J[i,i-1]  = -dFdl(le,l0[i],k,alpha)

        # com a sua propria posicao
        J[i,i]   += dFdl(le,l0[i],k,alpha) + dFdl(ld,l0[i+1],k,alpha)

        # com a posicao da massa a sua direita
        J[i,i+1]  = -dFdl(ld,l0[i+1],k,alpha)

    # variacao da ultima particula
    # com a posicao da mola a sua esquerda
    le = x[N-1] - x[N-2]
    ld = L - x[N-1]

    J[N-1,N-2]  = -dFdl(le,l0[N-1],k,alpha)

    # com a sua propria posicao
    J[N-1,N-1]  = dFdl(le,l0[N-1],k,alpha) + dFdl(ld,l0[N],k,alpha)
    
    return J;
