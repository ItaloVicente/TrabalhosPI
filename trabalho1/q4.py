# Para esta questão, escolhi a imagem de um anel planetário que contém um ponto
# branco bem definido (a luz de uma estrela que atravessa o anel). Achei essa característica interessante pois,
# posteriormente, ao aplicarmos as transformações geométricas (inversão de linhas e
# espelhamentos), essa estrela servirá como um excelente ponto de referência visual
# para confirmar se as operações moveram os pixels para os eixos corretos.

import cv2
import numpy as np
import matplotlib.pyplot as plt

# Carregando a imagem original
img_colorida = cv2.imread('fotos/star-in-ring.jpg')

altura, largura, canais = img_colorida.shape

#Item a
# Criando a matriz vazia para o tom de cinza (mesma coisa das questoes anteriores)
img_a_cinza = np.zeros((altura, largura), dtype=np.uint8)

for y in range(altura):
    for x in range(largura):
        b = img_colorida[y, x, 0]
        g = img_colorida[y, x, 1]
        r = img_colorida[y, x, 2]

            # Fórmula da luminância
        pixel_cinza = int(0.299 * r + 0.587 * g + 0.114 * b)

        if pixel_cinza > 255:
            pixel_cinza = 255

        img_a_cinza[y, x] = pixel_cinza

#Item b, vamos usar a formula da imagem negativa, onde vamos em cada pixel e usar s = L - 1 - r, onde L é o número de
# níveis de cinza (256), L-1 é o valor máximo (255), r é o pixel original e s é o novo pixel.

# Criando a matriz vazia para a imagem negativa
img_b_negativo = np.zeros((altura, largura), dtype=np.uint8)

for y in range(altura):
    for x in range(largura):
        # Pegamos o valor do pixel da nossa imagem em tons de cinza do passo (a)
        pixel_original = img_a_cinza[y, x]

        # Aplicamos exatamente a sua lógica: 255 - valor original
        pixel_negativo = 255 - pixel_original

        # Salvamos na nova matriz
        img_b_negativo[y, x] = pixel_negativo


# Item c, A ideia é pegar um valor que está dentro de uma escala original [A, B] e descobrir qual é o valor equivalente
# dele em uma nova escala [C, D]. f(x) = (x - A) * (D - C) / (B - A) + C, x eh o pixel atual, A e B sao a escala original
# e C e D sao a nova escala

img_c_intervalo = np.zeros((altura, largura), dtype=np.uint8)

for y in range(altura):
    for x in range(largura):

        # Pegamos o pixel da imagem negativa (passo b)
        pixel_original = img_a_cinza[y, x]

        # Aplicamos a fórmula simplificada
        # Usamos float na divisão para não perder as casas decimais antes da hora
        novo_pixel = (pixel_original / 255.0) * 100.0 + 100.0

        # Convertemos para inteiro para salvar na imagem
        novo_pixel = int(novo_pixel)

        # Uma garantia de segurança para manter estritamente entre 100 e 200
        if novo_pixel > 200: novo_pixel = 200
        if novo_pixel < 100: novo_pixel = 100

        # Salvamos na nova matriz
        img_c_intervalo[y, x] = novo_pixel


# Item d, a formula eh basicamente pegar o inverso das linhas que sao pares, entao para as linhas y, tal que y%2 = 0,
# vamos usar a formula para inverter, que eh nova_posicao_x = (largura - 1) - x

img_d_linhas_pares = np.zeros((altura, largura), dtype=np.uint8)

for y in range(altura):
    for x in range(largura):

        # Se a linha for PAR (o resto da divisão por 2 é zero)
        if y % 2 == 0:
            # Pegamos o pixel da imagem cinza original
            pixel = img_a_cinza[y, x]

            # Calculamos a posição invertida no eixo X
            x_invertido = (largura - 1) - x

            # Colocamos o pixel na posição invertida da nova imagem
            img_d_linhas_pares[y, x_invertido] = pixel

        # Se a linha for ÍMPAR
        else:
            # Apenas copiamos o pixel exatamente para a mesma posição
            pixel = img_a_cinza[y, x]
            img_d_linhas_pares[y, x] = pixel

# Item e. A logica usa uma formula de inversao espacial semelhante a do item anterior, mas em vez de inverter horizontalmente, agora vamos inverter a posicao do pixel verticalmente (eixo Y), pegando a metade de cima da imagem e espelhando para a metade de baixo.

img_e_espelho_topdown = np.zeros((altura, largura), dtype=np.uint8)

# Calculamos o índice da linha que divide a imagem ao meio
# Usamos // para garantir que o resultado seja um número inteiro
metade_y = altura // 2

for y in range(altura):
    for x in range(largura):

        # Se estivermos na METADE SUPERIOR da imagem
        if y < metade_y:
            # Apenas copiamos o pixel original para a mesma posição
            pixel = img_a_cinza[y, x]
            img_e_espelho_topdown[y, x] = pixel

        # Se estivermos na METADE INFERIOR da imagem
        else:
            # Calculamos qual linha da metade superior corresponde a este ponto
            # usando a fórmula de espelhamento vertical
            y_origem_espelhada = (altura - 1) - y

            # Pegamos o pixel da linha de cima correspondente
            pixel = img_a_cinza[y_origem_espelhada, x]

            # Salvamos na nossa posição atual (na metade de baixo)
            img_e_espelho_topdown[y, x] = pixel

#Item f, agora vamos praticamente colocar a imagem de cabeca para baixo, pegando a primeira linha e colocando
# como ultima, a ultima vem para a primeira, etc, so pegar a logica do item E e aplicar para todas linhas

img_f_flip_vertical_total = np.zeros((altura, largura), dtype=np.uint8)

for y in range(altura):
    for x in range(largura):
        # Pegamos o pixel da imagem cinza original (a)
        pixel = img_a_cinza[y, x]

        # Calculamos a posição invertida no eixo Y
        y_invertido = (altura - 1) - y

        # Colocamos o pixel na posição invertida da nova imagem
        # Nota: O eixo X (largura) permanece idêntico, só mudamos a linha.
        img_f_flip_vertical_total[y_invertido, x] = pixel

# Aqui vou so fazer um mosaico e salvar:

lista_imagens = [
    img_a_cinza, img_b_negativo, img_c_intervalo,
    img_d_linhas_pares, img_e_espelho_topdown, img_f_flip_vertical_total
]

lista_titulos = [
    '(a) Tons Cinza', '(b) Negativo', '(c) Intervalo [100, 200]',
    '(d) Linhas Pares Inversas', '(e) Espelho Top-Down', '(f) Flip Vertical Total'
]

print("Iniciando a geração do mosaico de comparação...")

# Criei uma figura do Matplotlib com uma grade de 2 linhas por 3 colunas
# figsize=(18, 10) define o tamanho físico da imagem final (largura x altura)
fig, axes = plt.subplots(2, 3, figsize=(18, 10))

# axes[i] é uma matriz 2x2. Para facilitar, 'achatamos' ela para 1D usando ravel()
# Assim, podemos usar um laço simples de 0 a 5.
axes_achatado = axes.ravel()

# Populando o mosaico
for i in range(len(lista_imagens)):
    # Exibimos a imagem no subgráfico i
    # cmap='gray', vmin=0, vmax=255 garante a exibição correta de cinza 8-bit
    axes_achatado[i].imshow(lista_imagens[i], cmap='gray', vmin=0, vmax=255)

    # Adicionamos o título correspondente
    axes_achatado[i].set_title(lista_titulos[i], fontsize=14)

    # Escondemos os eixos (réguas de pixels) para ficar estético
    axes_achatado[i].axis('off')

# Ajustando espaçamento automático para as imagens não ficarem grudadas
plt.tight_layout()

nome_mosaico_final = 'mosaico_maratona_pdi_estatring.png'
plt.savefig(nome_mosaico_final, dpi=300, bbox_inches='tight')
print(f"Sucesso! Mosaico de comparação final salvo em '{nome_mosaico_final}'")

"""
Análise das Transformações da Imagem:

(b) Negativo: O negativo inverte a escala de intensidades, mas mantém a diferença relativa entre os pixels. Por isso, 
a  luz da estrela, que originalmente era o ponto de maior intensidade (branco), passou a ser o ponto de menor 
intensidade (preto absoluto), continuando em total destaque contra o fundo do anel que ficou mais claro.

(c) Intervalo [100, 200]: O contraste geral da imagem sofreu uma queda drástica e o fundo espacial deixou de ser preto 
absoluto. Isso é o comportamento esperado, pois houve uma compressão do alcance dinâmico: a escala de intensidades que 
antes tinha 256 níveis de cinza foi espremida para apenas 101 níveis. Com menos "degraus" de cinza disponíveis, 
a diferença visual entre o anel e o espaço diminui drasticamente, resultando em uma imagem "lavada".

(d) Linhas Pares Inversas: Como os anéis da imagem original estão na diagonal, a inversão horizontal apenas das linhas 
pares criou um efeito visual de entrelaçamento (ou malha). Houve uma intercalação nítida entre os pixels cinzas do anel 
e os pixels escuros do espaço, gerando um padrão de interferência em ziguezague. 
A luz da estrela também foi "fatiada" e replicada no eixo oposto.

(e) Espelho Top-Down: O algoritmo de simetria reflexiva funcionou perfeitamente. Como a luz da estrela original estava 
na metade superior, a cópia invertida gerou uma segunda estrela exatamente na mesma coluna, mas na parte inferior. 
As linhas diagonais dos anéis formaram um padrão perfeitamente simétrico em formato de "V" (ou seta).

(f) Flip Vertical Total: A imagem comprova a rotação de 180 graus no eixo X. A imagem foi posta inteiramente de cabeça 
para baixo, movendo a luz da estrela da região superior para a região inferior, preservando a sua posição horizontal.
"""