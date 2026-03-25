#Imagens de Astronomia geralmente nao possuem muitas sombras boas para fazermos contornos, a nao ser do planeta,
# mas encontrei um dataset no site https://www.nytimes.com/interactive/2017/09/14/science/cassini-saturn-images.html
# e nesse site pude encontrar a foto de um lago de metano no planeta Tita, nessa foto tem ramos de um lago que podem simular bem um contorno


import cv2
import numpy as np
import math # Para uso do pi preciso e exp, ou sin ou cos

#carregando imagem e dimensoes
img_colorida = cv2.imread('fotos/lago-titan.jpg')
altura, largura, canais = img_colorida.shape

#Criar uma nova imagem (matriz) vazia, apenas com zeros, do mesmo tamanho
#dtype=np.uint8 garante que os valores vão de 0 a 255 640 por 610, exatamente como esta na imagem
img_cinza = np.zeros((altura, largura), dtype=np.uint8)

print(f"Processando imagem de {largura}x{altura} pixels...")

#Item I
#Aqui vou percorrer a matriz
for y in range(altura):
        for x in range(largura):
            # Extrair os valores de Azul (B), Verde (G) e Vermelho (R) do pixel (y, x)
            b = img_colorida[y, x, 0]
            g = img_colorida[y, x, 1]
            r = img_colorida[y, x, 2]

            #Vou usar uma formula de conversao de RGB para escala de cinza convencional, poderia ser a media entre os 3 tambem, mas pela minha pesquisa a formula de luminacia seria mais usual (0-255)
            valor_cinza = int(0.299 * r + 0.587 * g + 0.114 * b)

            #Isso garante que nao passe de 255
            if valor_cinza > 255:
                valor_cinza = 255

            # atribui o novo valor em escala de cinza
            img_cinza[y, x] = valor_cinza
cv2.imwrite('lago-titan-cinza.jpg', img_cinza)
a = input("Processamento concluído! Imagem salva como 'lago-titan-cinza.jpg'. Precione enter para continuar")

#Item II
#No slide 3, pagina 17 temos a formula para aplicar o filtro galssiano, entretanto esse filtro seria para casos unidimencionais e foi necessario transformar em uma versao 2D para aplicarmos a mascara 21x21
#Lembrando que como a máscara tem 21x21 pixels, o "centro" dela fica no pixel de índice 10. Se tentarmos aplicar essa máscara no pixel (0, 0) da imagem, a máscara vai tentar ler pixels nas posições -10, -9, etc., que não existem!
# A solução clássica é o Zero-Padding: vou criar uma "moldura" de 10 pixels de zeros (preto) em volta da imagem inteira antes de passar o filtro.

tamanho_mascara = 21
offset = tamanho_mascara // 2  # Isso dá 10. O centro é 0, vai de -10 a +10.
sigma = 3.0  # Controle do desfoque (variância, coisa da formula)

# Aqui estou criando uma matriz vazia para a mascara
kernel = np.zeros((tamanho_mascara, tamanho_mascara), dtype=np.float32)
soma_kernel = 0.0

# Preenchendo a máscara usando a fórmula Gaussiana 2D
for y in range(-offset, offset + 1):
    for x in range(-offset, offset + 1):
        # Calculando G(x,y)
        termo1 = 1 / (2 * math.pi * sigma ** 2)
        termo2 = math.exp(-(x ** 2 + y ** 2) / (2 * sigma ** 2))
        valor = termo1 * termo2

        kernel[y + offset, x + offset] = valor
        soma_kernel += valor

#Normalizando
for i in range(tamanho_mascara):
        for j in range(tamanho_mascara):
            kernel[i, j] /= soma_kernel

#Resolvendo a questao das bordas com uma borda preta de 10 pixels de cada lado
nova_altura = altura + (2 * offset)
nova_largura = largura + (2 * offset)
img_padded = np.zeros((nova_altura, nova_largura), dtype=np.uint8)

# Copiando a imagem original para o "meio" dessa nova imagem com bordas
for y in range(altura):
    for x in range(largura):
        img_padded[y + offset, x + offset] = img_cinza[y, x]

#Imagem final da saida com a questao da borda
img_desfocada = np.zeros((altura, largura), dtype=np.uint8)

for y in range(altura):
    # Aqui coloquei so um feedback visual para eu saber que o script esta funcionando
    if y % 50 == 0:
        print(f"Processando linha {y} de {altura}...")

    for x in range(largura):

        soma_pixel = 0.0

        # Percorrendo a máscara 21x21 para multiplicar pelos pixels vizinhos
        for ky in range(tamanho_mascara):
            for kx in range(tamanho_mascara):
                # Pega o valor do pixel vizinho na imagem com borda
                pixel_vizinho = img_padded[y + ky, x + kx]

                # Pega o peso correspondente na máscara gaussiana
                peso = kernel[ky, kx]

                # Acumula o valor
                soma_pixel += pixel_vizinho * peso

        # Salva o pixel resultante
        img_desfocada[y, x] = int(soma_pixel)

cv2.imwrite('lago-titan-desfocada.jpg', img_desfocada)
a = input("Sucesso! Imagem salva como 'lago-titan-desfocada.jpg'. Precione enter para continuar")

#Item III

# comparacao entre o desfocado e o original, O pixel original e o pixel desfocado terão valores quase idênticos. Quando você divide um número por ele mesmo (ex: 150 / 150), o resultado é 1. Se multiplicarmos isso pela escala máxima de cores (255), o pixel vira 255 (Branco puro). Ou seja, áreas sem detalhes viram o papel em branco. Isso acontece em areas lisas, sem bordas.
# em contornos fortes, Um pixel escuro na borda original vai ficar mais claro na versão desfocada porque "puxou" a luz do vizinho. Quando você divide o valor escuro original (menor) pelo valor desfocado (maior), o resultado é uma fração pequena. Multiplicando por 255, você obtém um tom escuro. Aqui que o traco do lapis aparece.

# Preciso tomar cuidado com o pixel preto, onde eh 0, nao da para dividir por 0

img_esboco = np.zeros((altura, largura), dtype=np.uint8)

for y in range(altura):
    for x in range(largura):

        # Peguei os valores e convertemos para inteiro maior, melhor ser inteiros
        pixel_orig = int(img_cinza[y, x])
        pixel_blur = int(img_desfocada[y, x])

        #Problema da Divisão
        if pixel_blur == 0:
            # Se o denominador for zero, defini como branco puro
            novo_pixel = 255
        else:
            # A fórmula: (Original / Desfocada) * 255
            valor = (pixel_orig * 255) / pixel_blur

            # Se o resultado passar de 255, deixei branco
            if valor > 255:
                novo_pixel = 255
            else:
                novo_pixel = int(valor)

        #Salvando o pixel na imagem final
        img_esboco[y, x] = novo_pixel

#Salvando o resultado
cv2.imwrite('lago-titan-esboco-final.jpg', img_esboco)
print("Pronto! O efeito de esboço a lápis foi salvo como 'lago-titan-esboco-final.jpg'.")