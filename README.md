# cacaubot

Pipeline de Visão Robótica — Detecção e Classificação de Moniliophthora perniciosa em frutos de cacau.

Etapas:
  (i)   Detecção do fruto: Agrupamento K-Means no espaço CIELAB (canais a*, b*) + filtros de croma e forma.
  (ii)  Segmentação da lesão: Limiar de Otsu interno + contraste relativo de brilho (HSV) + morfologia.
  (iii) Classificação: Cálculo de severidade (%) e limiar de decisão (Saudável vs. Doente).

Estrutura de pastas:
  ~/cacaubot/imagens/dataset_padronizado/doente
  ~/cacaubot/imagens/dataset_padronizado/sadio
  ~/cacaubot/imagens/dataset_3d
  ~/cacaubot/code/pipeline_original_v3

Bibliotecas Python necessárias:
  `opencv-python`
  `numpy`

Resultados Gerados
- Painéis visuais (`.png`): Comparativo lado a lado da detecção do fruto, máscara da lesão e diagnóstico final.
- Relatório (`relatorio_metricas.csv`): Métricas detalhadas de área em pixels e percentual de severidade de cada amostra.

  
<img width="1500" height="500" alt="DOENTE_imagem21" src="https://github.com/user-attachments/assets/95075e44-096b-4db9-8570-1d9ba60d517a" />
<img width="1500" height="500" alt="SADIO_imagem5" src="https://github.com/user-attachments/assets/9156742d-c3e6-4963-8f77-f3696af6780c" />
<img width="4956" height="1420" alt="DOENTE_3d_dataset_2" src="https://github.com/user-attachments/assets/7af70e10-fe16-4e45-8a19-c1306fab4c98" />
<img width="5034" height="1418" alt="DOENTE_3d_dataset_5" src="https://github.com/user-attachments/assets/8af744c1-0263-4fab-9515-15d6ea0780ee" />

