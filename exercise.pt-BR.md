[English](exercise.md) | [🇧🇷 Português (Brasil)](exercise.pt-BR.md)

# Uma palavra pode olhar para o futuro?

Em **“A bolsa caiu”**, vamos calcular uma saída da atenção na posição de “bolsa”. Quanto ela muda se o modelo já puder ler “caiu”?

O exercício usa três palavras como unidades de texto e uma dimensão por valor. Escolhi os números para facilitar a conta. Eles não representam uma previsão financeira nem a saída de um modelo treinado.

## Faça a conta

Imagine que a consulta de “bolsa” já foi comparada com a chave de cada palavra. A tabela mostra os escores resultantes. A última coluna contém os valores que a atenção vai combinar.

| Palavra | Escore | Exponencial do escore | Valor |
|---|---:|---:|---:|
| A | 0 | 1 | 2 |
| bolsa | ln(2) | 2 | 8 |
| caiu | 0 | 1 | 26 |

1. Divida cada exponencial pela soma das três. Esse cálculo, chamado *softmax*, produz pesos que somam 1.
2. Multiplique cada peso pelo valor da mesma linha e some os produtos. Quanto vale a saída?
3. Agora imagine que o modelo está tentando prever a palavra seguinte a “bolsa”. A máscara causal só permite consultar “A” e “bolsa”. Refaça as duas contas usando apenas essas linhas.
4. Se o valor de “caiu” passar de 26 para −30, qual das saídas muda?

<details>
<summary>Ver a solução comentada</summary>

Com a frase inteira, as exponenciais somam 4. Os pesos são 1/4, 2/4 e 1/4. A saída é **(2 + 2 × 8 + 26) / 4 = 11**.

Com a máscara, as exponenciais permitidas somam 3. Os pesos são 1/3, 2/3 e 0. A saída é **(2 + 2 × 8) / 3 = 6**. Apagar o último termo depois de calcular os pesos daria 4,5, porque os dois pesos restantes somariam apenas 3/4.

Se o último valor for −30, a saída com a frase inteira passa para **−3**. A saída com a máscara continua em **6**. Essa é uma forma de testar se a posição consultada recebeu informação do futuro.

Repare ainda que “bolsa” tem o maior peso. Na primeira conta, “caiu” contribui com 6,5 para a soma, enquanto “bolsa” contribui com 4. Para interpretar a soma, precisamos olhar também para os valores.

</details>

## Confira em Python

Com Python 3 instalado, execute o [exemplo](examples/attention.py) na pasta deste repositório.

```bash
python3 examples/attention.py
```

O programa usa apenas a biblioteca padrão. Experimente trocar o escore de “bolsa” por zero e prever as novas médias antes de rodar de novo.

Em um transformer, cada valor pode ter várias dimensões. A operação acima combina cada dimensão com os mesmos pesos de uma cabeça de atenção. Veja a seção 3.2.1 de [*Attention Is All You Need*](books-and-papers.pt-BR.md#transformers) e a [explicação visual](videos.pt-BR.md).

[Voltar ao guia](README.pt-BR.md)


[Início](README.pt-BR.md)
