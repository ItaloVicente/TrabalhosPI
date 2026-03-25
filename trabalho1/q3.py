# Nessa questao vou tentar colocar a lua da questao 2 no centro do lago de titan
# Para isso, vou colocar pesos para cada imagem e ver como fica a interacao entre as imagens
# a formula basicamente eh PixelResultante = wA * PixelA + wB * PixelB, onde wA e wB sao os pesos para as imagens, a soma desses pesos tem que dar 1

import cv2
import numpy as np
import matplotlib.pyplot as plt

# A funcao para transformar em escala de cinza abordada nas outras questoes
def converter_para_cinza_na_mao(img_colorida):
    if img_colorida is None: return None
    altura, largura, canais = img_colorida.shape
    img_cinza = np.zeros((altura, largura), dtype=np.uint8)
    for y in range(altura):
        for x in range(largura):
            b, g, r = img_colorida[y, x]
            # Fórmula da Luminância
            valor_cinza = int(0.299 * r + 0.587 * g + 0.114 * b)
            if valor_cinza > 255: valor_cinza = 255
            img_cinza[y, x] = valor_cinza
    return img_cinza

print("Carregando e preparando as imagens...")

img_lua_bgr = cv2.imread('fotos/lua.jpeg')
img_titan_bgr = cv2.imread('fotos/lago-titan.jpg')

img_A_cinza = converter_para_cinza_na_mao(img_lua_bgr)  # Imagem A: Lua
img_B_cinza = converter_para_cinza_na_mao(img_titan_bgr)  # Imagem B: Titã

# Garantindo o mesmo tamanho
# Como a Lua tem dimensoes maiores, transformar titan no tamanho da lua
altura_alvo, largura_alvo = img_A_cinza.shape
# cv2.resize é permitido para preparação
img_B_redimensionada = cv2.resize(img_B_cinza, (largura_alvo, altura_alvo))

# Convertendo para float para os cálculos
# Fundamental para que pesos decimais funcionem e para evitar overflow na soma
A = img_A_cinza.astype(np.float64)
B = img_B_redimensionada.astype(np.float64)

# Aqui vou realizar as combinacoes, seguindo as fórmulas exatas da imagem de exemplo, isso eh feito com uma soma simples seguindo a formula
print("Calculando as combinações ponderadas...")

# (c) Predominância de Titã (80%)
res_c_float = 0.2 * A + 0.8 * B

# (d) Média Simples (50% / 50%)
res_d_float = 0.5 * A + 0.5 * B

# (e) Predominância da Lua (80%)
res_e_float = 0.8 * A + 0.2 * B

# Convertendo de volta para uint8 (0-255)
# Usamos np.clip para garantir que nenhum valor passe de 255 antes de converter
img_c = np.clip(res_c_float, 0, 255).astype(np.uint8)
img_d = np.clip(res_d_float, 0, 255).astype(np.uint8)
img_e = np.clip(res_e_float, 0, 255).astype(np.uint8)

#Aqui so estou fazendo o mosaico com as diferentes combinacoes
print("Gerando tira de comparação final...")

# Lista organizada para o mosaico (tira horizontal de 5 imagens)
config_mosaico = [
    (img_A_cinza, "(a) imagem A (Lua)"),
    (img_B_redimensionada, "(b) imagem B (Titã)"),
    (img_c, "(c) 0.2*A + 0.8*B"),
    (img_d, "(d) 0.5*A + 0.5*B"),
    (img_e, "(e) 0.8*A + 0.2*B")
]

num_imagens = len(config_mosaico)
fig, axes = plt.subplots(1, num_imagens, figsize=(25, 5))

# Populando o mosaico
for i in range(num_imagens):
    imagem, titulo = config_mosaico[i]
    axes[i].imshow(imagem, cmap='gray', vmin=0, vmax=255)
    axes[i].set_title(titulo, fontsize=14)
    axes[i].axis('off')

plt.tight_layout()

# Salvando a imagem final da tira no disco
nome_tira_final = 'combinacao_ponderada_lua_titan_tira.png'
plt.savefig(nome_tira_final, dpi=300, bbox_inches='tight')
print(f"Sucesso! Tira de comparação salva em '{nome_tira_final}'")

"""
Analise: Analisando o resultado, a imagem mostra que, a depender do peso escolhido na conta, uma imagem acaba ficando 
sobreposta à outra, criando um efeito de transparência. A parte escura do espaço nas fotos mostra muito bem essa fusão 
entre as partes. Como o espaço é um fundo escuro e uniforme, fica muito mais fácil e nítido perceber quando os detalhes
da outra foto estão sendo introduzidos na imagem.
"""