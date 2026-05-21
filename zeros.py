import numpy as np
from sistemas import *

def metodo_dicotomia(f, a, b, eps, nitermax, verb): 
  """
  Implementa o método da dicotomia para aproximar a raiz de F com precisão eps, partindo do intervalo inicial [a,b]

  Entradas:
  - F: função cuja raiz se deseja aproximar
  - a: extremidade esquerda do intervalo inicial
  - b: extremidade direita do intervalo inicial
  - eps: precisão desejada (a ser usada no critério de parada)
  - nitermax: número máximo de iterações
  - verb: controla a quantidade de informações impressas na tela (verb = 0: impressão mínima; verb = 1: impressão detalhada)

  Saídas:
  - x: raiz estimada após o critério de parada ser satisfeita ou o número máximo de iterações ser atingido
  - x_all: vetor (np.array) contendo as aproximações obtidas em cada iteração (pode ser construído usando a função np.append)
  """
  
  x_all = np.empty(0, dtype = float)   ## inicializa o vetor contendo todas as aproximações

  for i in range(nitermax):            ## iterações até um número máximo de iterações
    x = (a + b) / 2                     ## calcula a aproximação nessa iteração, em função do intervalo atual [a,b]
    x_all = np.append(x_all, x)        ## guarda a aproximação no vetor de aproximações
    if np.abs(b - a) < 2 * eps:        ## critério de parada garantindo que o erro |x - \xi| seja menor que \epsilon
      break

    ## f calculada em x, a e b
    fx = f(x)
    fa = f(a)
    fb = f(b)

    if np.abs(fx) < eps:               ## critério de parada: se f calculada na aproximação for muito pequeno
      break

    if verb == 1:
      print(f"iteracao = {i}: a = {a}, b = {b}, x = {x}")
      
    ## Atualizar o intervalo em função do sinal de f(x)
    if fa * fx < 0:
      b = x
    else:
      a = x 

  return x, x_all


def metodo_Newton(f, dfdx, x0, eps, nitermax, verb):
  """
  Implementa o método de Newton para aproximar a raiz de f com precisão eps, partindo do chute inicial x0
  onde f é uma função de R^N em R^N
  Supõe-se que a matriz Jacobiana é tridiagonal

  Entradas:
  - f   (função): função de R^N em R^N cuja raiz se deseja aproximar
  - dfdx (função): derivadas de F em relacao a x (para um dado "x" deve retornar uma matriz "Jacobiana", dFdx)
  - x0  (float) : chute inicial
  - eps (float) : precisão desejada (a ser usada no critério de parada)
  - nitermax (int) : número máximo de iterações
  - verb (int): controla a quantidade de informações impressas na tela (verb = 0: impressão mínima; verb = 1: impressão detalhada)

  Saídas:
  - x (float): raiz estimada após o critério de parada ser satisfeita ou o número máximo de iterações ser atingido
  - x_all: vetor (np.array) contendo as aproximações obtidas em cada iteração (pode ser construído usando a função np.append)
  """
  x_all = []                               ## inicializa o vetor contendo todas as aproximações
  x_all.append(x0)                         ## Guarda o chute inicial

  for i in range(1,nitermax):              ## iterações até um número máximo de iterações
    
    x_atual = x_all[i-1] 
                            ## pega a aproximação da iteração anterior
    fx      = f(x_atual)                ## calcula a "F" nesta iteração
    Jac     = dfdx(x_atual)              ## calcula a matriz Jacobiana nesta iteração
    if np.isscalar(fx):
      dx = fx / Jac
      x = x_atual - dx
    else:
      dx = SistemaTridiagonal(Jac, -fx, verb=0)
      x = x_atual + dx
   
    nFx = np.linalg.norm(fx)                                      ## Norma de F(x)
    ndx = np.linalg.norm(dx)                                      ## Norma da atualização da solução

    x_all.append(x)                                               ## Guarda x_{k+1}

    if verb == 1:
      print(f"iteracao = {i}: x[0] = {x}, norma do resíduo (|Fx|): {nFx}, norma do incremento (|dx|): {ndx} ")    ## Impressão de informações sobre a solução
    else:
      print(f"iteracao = {i}: norma do resíduo (|Fx|): {nFx}, norma do incremento (|dx|): {ndx} ")    ## Impressão de informações sobre a solução
    
    if (np.linalg.norm(fx)) < eps:               ## critério de parada garantindo que o erro |x - \xi| seja menor que \epsilon
      break

  return x, x_all