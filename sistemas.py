import numpy as np

def LUdec(A,verb):
  """
  Calcula a decomposição LU de uma matriz tridiagonal

  Entradas:
  - A   (array NxN): matriz
  - verb (int): controla a quantidade de informações impressas na tela (verb = 0: impressão mínima; verb = 1: impressão detalhada)

  Saídas:
  - L   (array NxN): matriz triangular inferior com diagonal igual a 1
  - U   (array NxN): matriz triangular superior
  """    
    
  N = len(A)
  U = np.zeros([N,N])
  L = np.identity(N)

  if N>1:
      # linha 1 da matriz
      U[0,0] = A[0,0]
      U[0,1] = A[0,1]

      for i in range(1,N-1):
          # linha i da matriz
          L[i,i-1] = A[i,i-1] / U[i-1,i-1]  
          U[i,i]   = A[i,i] - L[i,i-1] * U[i-1,i]
          U[i,i+1] = A[i,i+1]

      # linha n da matriz
      L[N-1,N-2] = A[N-1,N-2] / U[N-2,N-2]
      U[N-1,N-1] = A[N-1,N-1] - L[N-1,N-2] * U[N-2,N-1]

      if verb == 1:
          print("Vamos testar a decomposicao LU!!")
          print(f"A matriz original era A : {A}")
          print(f"A matriz L : {L}")
          print(f"A matriz U : {U}")
          AA = np.matmul(L,U)
          print(f"A matriz LU : {AA}")

  return L,U

def SistemaTridiagonal(A,b,verb):
    """
    Resolve um sistema tridiagonal Ax = b usando a fatoração de Crout da matriz.

    Entradas:
    - A: matriz tridiagonal de tamanho NxN
    - b: vetor de tamanho N (lado direito do sistema linear) 
    - verb: controla a quantidade de informações impressas na tela (verb = 0: impressão mínima; verb = 1: impressão detalhada)

    Saídas:
    - x: vetor de tamanho N (solução do sistema)
    """
    
    N = np.size(b)
    
    if N == 1:
        x = b / A[0,0]
    else:
        ## calcula a decomposição LU de A
        L,U = LUdec(A,verb)

        # Resolucao do sistema L U x = b
        # Etapa 1: resolução de L y = b

        y    = np.zeros(N) #[0 for i in range(n)]
        y[0] = b[0]

        for i in range(1,N):
            y[i] = b[i] - L[i,i-1] * y[i-1]

        # Etapa 2: resolução de U x = y

        x      = np.zeros(N)
        x[N-1] = y[N-1] / U[N-1,N-1]
        
        for i in range(N-2,-1,-1):
            x[i] = (y[i] - U[i,i+1] * x[i+1]) / U[i,i]

    return x;