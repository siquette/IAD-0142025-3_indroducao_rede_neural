# -*- coding: utf-8 -*-
"""
Created on Thu Sep 18 12:26:37 2025

@author: Rodrigo - H2R
"""

import os
# IMPORTANTE: A linha abaixo define a variável de ambiente para contornar
# o erro "OMP: Error #15" que pode ocorrer ao usar PyTorch e Matplotlib juntos.
# Ela deve ser executada ANTES de qualquer importação de torch ou matplotlib
# para garantir que as bibliotecas a reconheçam ao serem carregadas.
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
from torch.autograd import grad

# --- 1. Definição do Modelo da Rede Neural (PINN) ---
# A rede neural mapeia (x, y) para u(x, y)
class PINN(nn.Module):
    def __init__(self, input_dim, output_dim, hidden_layers, neurons_per_layer):
        super(PINN, self).__init__()
        
        # Cria uma lista de camadas para a rede neural
        layers = [nn.Linear(input_dim, neurons_per_layer)]
        # Utiliza a função de ativação Tanh, que é frequentemente preferida em PINNs 
        # por suas derivadas suaves, o que ajuda na computação de derivadas de ordem superior.
        # A Aula 6, página 18, menciona a importância da função de ativação.
        layers.append(nn.Tanh()) 
        
        # Adiciona camadas ocultas
        for _ in range(hidden_layers - 1):
            layers.append(nn.Linear(neurons_per_layer, neurons_per_layer))
            layers.append(nn.Tanh())
        
        # Camada de saída
        layers.append(nn.Linear(neurons_per_layer, output_dim))
        
        # Agrupa as camadas em um módulo sequencial
        self.net = nn.Sequential(*layers)
        
    def forward(self, x, y):
        # Concatena as coordenadas x e y para formar a entrada da rede
        inputs = torch.cat((x, y), dim=1)
        return self.net(inputs)

# --- 2. Definição da Função f(x, y) ---
# O termo fonte f(x, y) para a Equação de Poisson.
# Como o problema não especifica f(x, y), assumimos f(x, y) = 0 (Equação de Laplace).
# Você DEVE alterar esta função para o seu f(x, y) específico, se ele for diferente de zero.
def f_xy(x, y):
    """
    Define o termo fonte f(x, y) da Equação de Poisson.
    
    Argumentos:
        x (torch.Tensor): Coordenadas x.
        y (torch.Tensor): Coordenadas y.
        
    Retorna:
        torch.Tensor: O valor de f(x, y) para as coordenadas dadas.
    """
    # Para o caso da Equação de Laplace (f(x, y) = 0):
    return torch.zeros_like(x) 
    
    # Exemplo de um f(x, y) não-zero, se você tivesse uma solução analítica para validação:
    # return -2 * np.pi**2 * torch.sin(np.pi * x) * torch.sin(np.pi * y) 

# --- 3. Função de Perda da PINN ---
# Esta função calcula tanto a perda de física (PDE) quanto a perda das condições de contorno (BC).
def pinn_loss(model, x_interior, y_interior, x_bc, y_bc, u_bc_target):
    """
    Calcula a perda total para a PINN, combinando a perda da EDP e a perda das condições de contorno.
    
    Argumentos:
        model (nn.Module): O modelo da PINN.
        x_interior (torch.Tensor): Coordenadas x dos pontos interiores.
        y_interior (torch.Tensor): Coordenadas y dos pontos interiores.
        x_bc (torch.Tensor): Coordenadas x dos pontos de contorno.
        y_bc (torch.Tensor): Coordenadas y dos pontos de contorno.
        u_bc_target (torch.Tensor): Valores alvo de u nos pontos de contorno.
        
    Retorna:
        tuple: (perda_total, perda_pde, perda_bc)
    """
    # Garante que as entradas dos pontos interiores requerem gradientes para 
    # a diferenciação automática (Aula 6, página 16).
    x_interior.requires_grad_(True)
    y_interior.requires_grad_(True)
    
    # Previsão de u para os pontos interiores
    u_pred_interior = model(x_interior, y_interior)
    
    # --- Cálculo da Perda da EDP (Physics-informed loss) ---
    # Calculamos as primeiras derivadas parciais: du/dx e du/dy
    u_x = grad(u_pred_interior, x_interior, torch.ones_like(u_pred_interior), create_graph=True, retain_graph=True)[0]
    u_y = grad(u_pred_interior, y_interior, torch.ones_like(u_pred_interior), create_graph=True, retain_graph=True)[0]
    
    # Calculamos as segundas derivadas parciais: d2u/dx2 e d2u/dy2
    u_xx = grad(u_x, x_interior, torch.ones_like(u_x), create_graph=True, retain_graph=True)[0]
    u_yy = grad(u_y, y_interior, torch.ones_like(u_y), create_graph=True, retain_graph=True)[0]
    
    # Resíduo da EDP: (d^2u/dx^2 + d^2u/dy^2) - f(x,y) = 0
    f_val = f_xy(x_interior, y_interior)
    pde_residual = u_xx + u_yy - f_val
    loss_pde = torch.mean(pde_residual**2) # Penaliza o desvio da EDP
    
    # --- Cálculo da Perda das Condições de Contorno ---
    # Previsão de u para os pontos de contorno
    u_pred_bc = model(x_bc, y_bc)
    loss_bc = torch.mean((u_pred_bc - u_bc_target)**2) # Penaliza o desvio das BCs
    
    # --- Perda Total ---
    # A perda total é uma soma ponderada das perdas da EDP e das BCs.
    # A Aula 6, página 19, discute o equilíbrio entre as diferentes perdas (parâmetro alpha).
    # Aqui, para simplificar, usamos uma soma direta. Para problemas mais complexos,
    # pode ser útil ajustar os pesos.
    total_loss = loss_pde + loss_bc
    
    return total_loss, loss_pde, loss_bc

# --- 4. Geração de Dados de Treinamento ---
# Geramos pontos de colocação aleatórios para o interior e pontos nas fronteiras.
def generate_training_data(num_interior_points, num_bc_points):
    """
    Gera pontos de treinamento para a PINN.
    
    Argumentos:
        num_interior_points (int): Número de pontos aleatórios no interior do domínio.
        num_bc_points (int): Número total de pontos a serem distribuídos pelas fronteiras.
        
    Retorna:
        tuple: (x_interior, y_interior, x_bc, y_bc, u_bc_target)
    """
    # Pontos interiores (colocação): amostrados uniformemente no domínio [0,1]x[0,1]
    x_interior = torch.rand(num_interior_points, 1)
    y_interior = torch.rand(num_interior_points, 1)
    
    # Pontos de contorno: divididos igualmente entre as quatro fronteiras
    points_per_bc = num_bc_points // 4
    
    # Fronteira Inferior (y=0)
    x_bottom = torch.rand(points_per_bc, 1)
    y_bottom = torch.zeros_like(x_bottom)
    u_bottom_target = torch.sin(2 * np.pi * x_bottom)
    
    # Fronteira Superior (y=1)
    x_top = torch.rand(points_per_bc, 1)
    y_top = torch.ones_like(x_top)
    u_top_target = torch.sin(np.pi * x_top)
    
    # Fronteira Esquerda (x=0)
    y_left = torch.rand(points_per_bc, 1)
    x_left = torch.zeros_like(y_left)
    u_left_target = torch.zeros_like(x_left) # u(x=0, y) = 0
    
    # Fronteira Direita (x=1)
    y_right = torch.rand(points_per_bc, 1)
    x_right = torch.ones_like(y_right)
    u_right_target = torch.zeros_like(x_right) # u(x=1, y) = 0
    
    # Combina todos os pontos de contorno
    x_bc = torch.cat([x_bottom, x_top, x_left, x_right], dim=0)
    y_bc = torch.cat([y_bottom, y_top, y_left, y_right], dim=0)
    u_bc_target = torch.cat([u_bottom_target, u_top_target, u_left_target, u_right_target], dim=0)
    
    return x_interior, y_interior, x_bc, y_bc, u_bc_target

# --- 5. Loop de Treinamento ---
def train_pinn(model, optimizer, num_epochs, num_interior_points, num_bc_points):
    """
    Executa o loop de treinamento para a PINN.
    
    Argumentos:
        model (nn.Module): O modelo da PINN a ser treinado.
        optimizer (torch.optim.Optimizer): O otimizador.
        num_epochs (int): Número de épocas de treinamento.
        num_interior_points (int): Número de pontos interiores a serem gerados em cada iteração.
        num_bc_points (int): Número de pontos de contorno a serem gerados em cada iteração.
        
    Retorna:
        tuple: (history_loss, history_loss_pde, history_loss_bc) contendo o histórico das perdas.
    """
    history_loss = []
    history_loss_pde = []
    history_loss_bc = []

    for epoch in range(num_epochs):
        optimizer.zero_grad() # Zera os gradientes antes do cálculo

        # Reamostra os dados de treinamento em cada época.
        # Isso ajuda a evitar overfitting e garante que a rede explore diferentes partes do domínio,
        # conforme a Aula 6, página 20, sugere para a "Ressorteio dos pontos".
        x_interior, y_interior, x_bc, y_bc, u_bc_target = generate_training_data(num_interior_points, num_bc_points)
        
        # Move os dados de treinamento para o dispositivo correto (CPU/GPU)
        x_interior = x_interior.to(model.device)
        y_interior = y_interior.to(model.device)
        x_bc = x_bc.to(model.device)
        y_bc = y_bc.to(model.device)
        u_bc_target = u_bc_target.to(model.device)

        # Calcula a perda total
        total_loss, loss_pde, loss_bc = pinn_loss(model, x_interior, y_interior, x_bc, y_bc, u_bc_target)
        
        # Backpropagation e atualização dos pesos
        total_loss.backward()
        optimizer.step()
        
        # Armazena o histórico das perdas
        history_loss.append(total_loss.item())
        history_loss_pde.append(loss_pde.item())
        history_loss_bc.append(loss_bc.item())
        
        # Imprime o progresso a cada X épocas
        if (epoch + 1) % (num_epochs // 10) == 0: # Ajuste para imprimir 10 vezes durante o treino
            print(f'Época {epoch+1}/{num_epochs}, Perda Total: {total_loss.item():.6f}, Perda da EDP: {loss_pde.item():.6f}, Perda de Contorno: {loss_bc.item():.6f}')
            
    return history_loss, history_loss_pde, history_loss_bc

# --- Bloco Principal de Execução ---
if __name__ == "__main__":
    # --- Hiperparâmetros ---
    # Dimensões da entrada (x, y) e saída (u) da rede
    INPUT_DIM = 2 
    OUTPUT_DIM = 1 
    # Número de camadas ocultas e neurônios por camada
    HIDDEN_LAYERS = 4
    NEURONS_PER_LAYER = 50
    # Taxa de aprendizado para o otimizador
    LEARNING_RATE = 1e-3
    # Número de épocas de treinamento
    NUM_EPOCHS = 10000 # Reduzido para teste mais rápido
    # Número de pontos de treinamento para a perda da EDP e das BCs
    NUM_INTERIOR_POINTS = 10000
    NUM_BC_POINTS = 2000 # Distribuídos entre as 4 fronteiras

    # --- Configuração do dispositivo (CPU/GPU) ---
    # Se você tiver uma GPU NVIDIA e PyTorch com CUDA instalado, ele usará a GPU.
    # Caso contrário, usará a CPU. Isso acelera o treinamento.
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Usando dispositivo: {device}")

    # --- Inicialização do Modelo e Otimizador ---
    pinn_model = PINN(INPUT_DIM, OUTPUT_DIM, HIDDEN_LAYERS, NEURONS_PER_LAYER).to(device)
    # Adicionando o atributo 'device' ao modelo para fácil acesso dentro de train_pinn
    pinn_model.device = device 


    optimizer = torch.optim.Adam(pinn_model.parameters(), lr=LEARNING_RATE)

    print("Iniciando o treinamento da PINN...")
    loss_history, pde_loss_history, bc_loss_history = train_pinn(pinn_model, optimizer, NUM_EPOCHS, NUM_INTERIOR_POINTS, NUM_BC_POINTS)
    print("Treinamento concluído.")

    # --- 6. Visualização dos Resultados ---

    # Plotando o histórico de perdas durante o treinamento
    plt.figure(figsize=(12, 5))
    plt.plot(loss_history, label='Perda Total')
    plt.plot(pde_loss_history, label='Perda da EDP')
    plt.plot(bc_loss_history, label='Perda de Contorno')
    plt.xlabel('Época')
    plt.ylabel('Perda')
    plt.title('Histórico de Perdas do Treinamento da PINN')
    plt.yscale('log') # Escala logarítmica é útil para visualizar a queda da perda
    plt.legend()
    plt.grid(True)
    plt.show()

    # Plotando a solução prevista u(x,y) em todo o domínio
    # Cria uma grade densa de pontos para avaliação da solução
    num_points_grid = 100 
    x_test = torch.linspace(0, 1, num_points_grid).view(-1, 1).to(device)
    y_test = torch.linspace(0, 1, num_points_grid).view(-1, 1).to(device)
    
    # Cria uma grade 2D
    X_test, Y_test = torch.meshgrid(x_test.squeeze(), y_test.squeeze(), indexing='xy')
    
    # Achata a grade para passar pela rede neural
    x_flat = X_test.reshape(-1, 1)
    y_flat = Y_test.reshape(-1, 1)
    
    # Faz as previsões da PINN
    pinn_model.eval() # 
    with torch.no_grad(): # Desativa o cálculo de gradientes para inferência
        u_pred_flat = pinn_model(x_flat, y_flat)
    # Move o resultado para CPU e converte para numpy para plotagem
    u_pred_grid = u_pred_flat.reshape(num_points_grid, num_points_grid).cpu().numpy() 

    plt.figure(figsize=(9, 8)) 
    plt.imshow(u_pred_grid, extent=[0, 1, 0, 1], origin='lower', cmap='viridis') 
    plt.colorbar(label='u(x, y)') 
    plt.xlabel('x')
    plt.ylabel('y')
    plt.title('Solução Prevista u(x, y) pela PINN para a Equação de Poisson 2D')
    plt.show()

    # Plotando as condições de contorno para verificar a aderência da solução
    plt.figure(figsize=(15, 8)) 

    # Fronteira Inferior (y=0)
    x_bc_test_bottom = torch.linspace(0, 1, 100).view(-1, 1).to(device)
    y_bc_test_bottom = torch.zeros_like(x_bc_test_bottom).to(device)
    u_exact_bottom = torch.sin(2 * np.pi * x_bc_test_bottom)
    u_pred_bottom = pinn_model(x_bc_test_bottom, y_bc_test_bottom)

    plt.subplot(2, 2, 1)
    # Correção: .cpu().detach().numpy()
    plt.plot(x_bc_test_bottom.cpu().detach().numpy(), u_exact_bottom.cpu().detach().numpy(), 'r-', label='BC Exata')
    plt.plot(x_bc_test_bottom.cpu().detach().numpy(), u_pred_bottom.cpu().detach().numpy(), 'b--', label='PINN Predita')
    plt.title('Fronteira Inferior (y=0)')
    plt.xlabel('x')
    plt.ylabel('u')
    plt.legend()
    plt.grid(True)

    # Fronteira Superior (y=1)
    x_bc_test_top = torch.linspace(0, 1, 100).view(-1, 1).to(device)
    y_bc_test_top = torch.ones_like(x_bc_test_top).to(device)
    u_exact_top = torch.sin(np.pi * x_bc_test_top)
    u_pred_top = pinn_model(x_bc_test_top, y_bc_test_top)
    
    plt.subplot(2, 2, 2)
    # Correção: .cpu().detach().numpy()
    plt.plot(x_bc_test_top.cpu().detach().numpy(), u_exact_top.cpu().detach().numpy(), 'r-', label='BC Exata')
    plt.plot(x_bc_test_top.cpu().detach().numpy(), u_pred_top.cpu().detach().numpy(), 'b--', label='PINN Predita')
    plt.title('Fronteira Superior (y=1)')
    plt.xlabel('x')
    plt.ylabel('u')
    plt.legend()
    plt.grid(True)

    # Fronteira Esquerda (x=0)
    y_bc_test_left = torch.linspace(0, 1, 100).view(-1, 1).to(device)
    x_bc_test_left = torch.zeros_like(y_bc_test_left).to(device)
    u_exact_left = torch.zeros_like(x_bc_test_left)
    u_pred_left = pinn_model(x_bc_test_left, y_bc_test_left)

    plt.subplot(2, 2, 3)
    # Correção: .cpu().detach().numpy()
    plt.plot(y_bc_test_left.cpu().detach().numpy(), u_exact_left.cpu().detach().numpy(), 'r-', label='BC Exata')
    plt.plot(y_bc_test_left.cpu().detach().numpy(), u_pred_left.cpu().detach().numpy(), 'b--', label='PINN Predita')
    plt.title('Fronteira Esquerda (x=0)')
    plt.xlabel('y')
    plt.ylabel('u')
    plt.legend()
    plt.grid(True)

    # Fronteira Direita (x=1)
    y_bc_test_right = torch.linspace(0, 1, 100).view(-1, 1).to(device)
    x_bc_test_right = torch.ones_like(y_bc_test_right).to(device)
    u_exact_right = torch.zeros_like(x_bc_test_right)
    u_pred_right = pinn_model(x_bc_test_right, y_bc_test_right)

    plt.subplot(2, 2, 4)
    # Correção: .cpu().detach().numpy()
    plt.plot(y_bc_test_right.cpu().detach().numpy(), u_exact_right.cpu().detach().numpy(), 'r-', label='BC Exata')
    plt.plot(y_bc_test_right.cpu().detach().numpy(), u_pred_right.cpu().detach().numpy(), 'b--', label='PINN Predita')
    plt.title('Fronteira Direita (x=1)')
    plt.xlabel('y')
    plt.ylabel('u')
    plt.legend()
    plt.grid(True)
    plt.tight_layout() 
    plt.show()
