[English](README.md) | [🇧🇷 Português (Brasil)](README.pt-BR.md)

![Natália · BR → Shanghai](signal.svg)

# Fundamentos de IA · Atenção causal

**Se o modelo precisa completar “A bolsa ___”, como impedir que ele veja a resposta durante o treino?**

Sou Natália, mestranda em IA na Universidade Fudan. Nesta primeira aula, vamos investigar essa pergunta com três palavras, papel e lápis. Você só precisa saber calcular uma média ponderada.

**[Comece pelo desafio de 10 minutos →](exercise.pt-BR.md)** · [Abrir no Colab](https://colab.research.google.com/github/NataliaDeLimaBatista/ai-foundations/blob/main/notebooks/attention.ipynb) · [Ver o notebook](notebooks/attention.ipynb)

## O que cada posição pode consultar?

Durante o treino, a frase inteira pode estar disponível de uma vez. A máscara causal controla quais posições participam de cada cálculo. Leia uma linha por vez.

| Posição que consulta ↓ | A | bolsa | caiu |
|:---|:---:|:---:|:---:|
| A | ✓ | — | — |
| **bolsa** | ✓ | ✓ | — |
| caiu | ✓ | ✓ | ✓ |

Na segunda linha, a **consulta** de “bolsa” é comparada às **chaves** das posições permitidas. A *softmax* transforma os escores em pesos que somam 1. Esses pesos determinam como os **valores** são combinados.

## Roteiro de estudo

1. **Calcule.** No [exercício com solução comentada](exercise.pt-BR.md), compare a frase inteira com a segunda linha da tabela.
2. **Experimente.** No [notebook bilíngue](notebooks/attention.ipynb), altere o valor de “caiu”. Antes de executar, preveja qual saída vai mudar.
3. **Explique.** Por que zerar um peso depois da softmax sem recalcular os demais produz uma média incorreta?

Para conferir no computador, execute `python3 examples/attention.py` na raiz do projeto. O [código](examples/attention.py) usa apenas a biblioteca padrão do Python 3. Cada linha imprime a saída completa e a causal, nessa ordem. Os números são didáticos e não vêm de um modelo treinado.

## Para aprofundar

Assista ao segundo [vídeo sobre atenção](videos.pt-BR.md) e procure Q, K e V na seção 3.2.1 de [Attention Is All You Need](books-and-papers.pt-BR.md#transformers). A seção 3.2.3 explica como o decodificador bloqueia posições futuras.

[Livros e artigos](books-and-papers.pt-BR.md) · [Vídeos](videos.pt-BR.md)

## Contribua

Em qual etapa você teve dúvida? Abra uma [issue](https://github.com/NataliaDeLimaBatista/ai-foundations/issues) com a conta que tentou, sem dados pessoais. Para sugerir uma atividade, envie as duas versões, a fonte e um teste.
