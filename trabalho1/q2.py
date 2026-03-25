# Imagens de Astronomia são ótimas para se aplicar a correção gama para clarear a imagem
# (que normalmente é muito escura) e revelar detalhes que inicialmente não eram visíveis. Para isso, utilizei a foto do
# lado escuro da lua, focando no lado da sombra e fazendo uma analise.

import cv2
import numpy as np
import matplotlib.pyplot as plt # Usei apenas para eu fazer o mosaico em uma unica foto

#Item I

img_colorida = cv2.imread('fotos/lua.jpeg')

altura, largura, canais = img_colorida.shape

# Criando uma matriz vazia para armazenar os valores de 0.0 a 1.0
# Importante ressaltar que o float64 eh para permitir numeros decimais
img_normalizada = np.zeros((altura, largura), dtype=np.float64)

print(f"Processando imagem de {largura}x{altura} pixels...")
print("Convertendo para cinza e normalizando para o intervalo [0, 1]...")

for y in range(altura):
    for x in range(largura):

        # A seguir vou fazer a conversao para escala de cinza igual na questao 1
        b = img_colorida[y, x, 0]
        g = img_colorida[y, x, 1]
        r = img_colorida[y, x, 2]

        pixel_cinza = int(0.299 * r + 0.587 * g + 0.114 * b)

        if pixel_cinza > 255:
            pixel_cinza = 255

        #Convertendo do intervalo [0, 255] para [0, 1]
        pixel_float = pixel_cinza / 255.0

        #Salvando o valor na nossa nova matriz
        img_normalizada[y, x] = pixel_float

#Item II e III
#Vou seguir a formula do item B = A^(1/y) e gamas = 1.5, 2.5 e 3.5

imagens_para_exibir = []
titulos_para_exibir = []

imagens_para_exibir.append(img_colorida) # Guarei a imagem original para ser mostrada
titulos_para_exibir.append("imagem original")

imagens_para_exibir.append(img_normalizada) # Guarei a imagem normalizada para ser mostrada
titulos_para_exibir.append("imagem normalizada")

valores_gama = [1.5, 2.5, 3.5]

for gama in valores_gama:
    print(f"Aplicando a equação para gama = {gama} na mão...")

    # Criando a matriz vazia para receber os pixels finais (de 0 a 255), isso vai ser mostrado em uma fileira
    img_saida = np.zeros((altura, largura), dtype=np.uint8)

    # Percorrendo a nossa img_normalizada pixel a pixel
    for y in range(altura):
        for x in range(largura):

            # Pegamos o valor A (que já está entre 0.0 e 1.0)
            A = img_normalizada[y, x]

            # PASSO (ii): Aplicando a equação B = A^(1/γ)
            B = A ** (1.0 / gama)

            # PASSO (iii): Convertendo de volta para o intervalo [0, 255]
            novo_pixel = int(B * 255)

            # Aquela checagem padrao ja explicada anteriormente
            if novo_pixel > 255:
                novo_pixel = 255

            # Salvando na imagem de saída
            img_saida[y, x] = novo_pixel

    # Salvando o resultado com o nome específico do gama
    imagens_para_exibir.append(img_saida)
    titulos_para_exibir.append(f"gama {gama}")

#A seguir sou apenas eu montando o mosaico com as fotos
num_imagens = len(imagens_para_exibir)

fig, axes = plt.subplots(1, num_imagens, figsize=(20, 5))

# Populando o mosaico
for i in range(num_imagens):
    # Se a imagem for a normalizada (float64), a escala é de 0.0 a 1.0
    if imagens_para_exibir[i].dtype == np.float64:
        axes[i].imshow(imagens_para_exibir[i], cmap='gray', vmin=0.0, vmax=1.0)

    # Para todas as outras imagens (uint8 ou coloridas), a escala é de 0 a 255
    else:
        axes[i].imshow(imagens_para_exibir[i], cmap='gray', vmin=0, vmax=255)

    axes[i].set_title(titulos_para_exibir[i], fontsize=14)

    # Escondemos os eixos (réguas de pixels) para ficar estético
    axes[i].axis('off')

plt.tight_layout()  # Ajustando espaçamento automático

# Salvando a imagem final da tira no disco
nome_tira_final = 'comparacao_gama_lua_tira.png'
plt.savefig(nome_tira_final, dpi=300, bbox_inches='tight')
print(f"Sucesso! Tira de comparação salva em '{nome_tira_final}'")

# a seguir irei fazer uma analise do que percebi da foto e achei bastante interessante:
"""
Analisando as fotos, percebi que com o gamma = 2.5 consegui ter uma boa noção do lado que na imagem original estava 
escuro, iluminando e revelando detalhes da região oculta. Entretanto, se eu tentar iluminar mais ainda, como no caso do 
gamma = 3.5, ocorre a saturação dos pixels (a imagem acaba 'estourando') e perco bastantes detalhes do que já estava 
relativamente claro. Apesar do gama 3.5 me permitir ver nitidamente a Lua completamente iluminada e onde ficaria o seu 
limite físico, o custo visual é alto. Se eu fosse decidir um gama ideal, seria algo entre 2.0 e 2.5, pois consigo ter 
uma noção de onde a Lua termina e não 'estouro' tanto a imagem.
"""