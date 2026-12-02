# Documentação do aprendizado TD3+BC

Coleta observacional automática durante a campanha; mantém o treino e o protocolo intactos.

Última coleta: 2026-11-17T07:34:00.256500+00:00 UTC; 12000 episódios registrados.

[Relatório e gráficos da última coleta](coletas/20261117T073345_942874Z/LEIA_ME.md)

## Vídeos

MP4 de 20 s, 1280×720, 10 fps; vista 2D da telemetria real multicast.
Cada clipe acompanha JSON de metadados, prévia PNG e JSONL com Protobuf bruto em base64.

Incluem campanha ao vivo (treino/avaliação/resets); os contadores identificam episódios concluídos, não o quadro exato.

As gravações começaram quando solicitadas, sem recriar vídeos dos episódios anteriores.

- [td3bc_base_seed0_marco0000_20261116T031042Z.mp4](videos/td3bc_base_seed0_marco0000_20261116T031042Z.mp4)
- [td3bc_base_seed0_marco0250_20261116T031511Z.mp4](videos/td3bc_base_seed0_marco0250_20261116T031511Z.mp4)
- [td3bc_base_seed0_marco0500_20261116T033644Z.mp4](videos/td3bc_base_seed0_marco0500_20261116T033644Z.mp4)
- [td3bc_base_seed0_marco1000_20261116T041827Z.mp4](videos/td3bc_base_seed0_marco1000_20261116T041827Z.mp4)
- [td3bc_base_seed0_marco1500_20261116T050241Z.mp4](videos/td3bc_base_seed0_marco1500_20261116T050241Z.mp4)
- [td3bc_base_seed0_marco1900_20261116T053723Z.mp4](videos/td3bc_base_seed0_marco1900_20261116T053723Z.mp4)
- [td3bc_base_seed1_marco0000_20261116T090002Z.mp4](videos/td3bc_base_seed1_marco0000_20261116T090002Z.mp4)
- [td3bc_base_seed1_marco0250_20261116T092110Z.mp4](videos/td3bc_base_seed1_marco0250_20261116T092110Z.mp4)
- [td3bc_base_seed1_marco0500_20261116T094826Z.mp4](videos/td3bc_base_seed1_marco0500_20261116T094826Z.mp4)
- [td3bc_base_seed1_marco1000_20261116T104000Z.mp4](videos/td3bc_base_seed1_marco1000_20261116T104000Z.mp4)
- [td3bc_base_seed1_marco1500_20261116T112806Z.mp4](videos/td3bc_base_seed1_marco1500_20261116T112806Z.mp4)
- [td3bc_base_seed1_marco1900_20261116T120235Z.mp4](videos/td3bc_base_seed1_marco1900_20261116T120235Z.mp4)
- [td3bc_base_seed2_marco0000_20261116T152548Z.mp4](videos/td3bc_base_seed2_marco0000_20261116T152548Z.mp4)
- [td3bc_base_seed2_marco0250_20261116T154704Z.mp4](videos/td3bc_base_seed2_marco0250_20261116T154704Z.mp4)
- [td3bc_base_seed2_marco0500_20261116T161232Z.mp4](videos/td3bc_base_seed2_marco0500_20261116T161232Z.mp4)
- [td3bc_base_seed2_marco1000_20261116T165855Z.mp4](videos/td3bc_base_seed2_marco1000_20261116T165855Z.mp4)
- [td3bc_base_seed2_marco1500_20261117T033502Z.mp4](videos/td3bc_base_seed2_marco1500_20261117T033502Z.mp4)
- [td3bc_base_seed2_marco1900_20261117T040922Z.mp4](videos/td3bc_base_seed2_marco1900_20261117T040922Z.mp4)
- [td3bc_uvf_seed0_marco0000_20261116T054828Z.mp4](videos/td3bc_uvf_seed0_marco0000_20261116T054828Z.mp4)
- [td3bc_uvf_seed0_marco0250_20261116T061031Z.mp4](videos/td3bc_uvf_seed0_marco0250_20261116T061031Z.mp4)
- [td3bc_uvf_seed0_marco0500_20261116T063241Z.mp4](videos/td3bc_uvf_seed0_marco0500_20261116T063241Z.mp4)
- [td3bc_uvf_seed0_marco1000_20261116T071835Z.mp4](videos/td3bc_uvf_seed0_marco1000_20261116T071835Z.mp4)
- [td3bc_uvf_seed0_marco1500_20261116T080601Z.mp4](videos/td3bc_uvf_seed0_marco1500_20261116T080601Z.mp4)
- [td3bc_uvf_seed0_marco1900_20261116T084652Z.mp4](videos/td3bc_uvf_seed0_marco1900_20261116T084652Z.mp4)
- [td3bc_uvf_seed1_marco0000_20261116T121719Z.mp4](videos/td3bc_uvf_seed1_marco0000_20261116T121719Z.mp4)
- [td3bc_uvf_seed1_marco0250_20261116T123801Z.mp4](videos/td3bc_uvf_seed1_marco0250_20261116T123801Z.mp4)
- [td3bc_uvf_seed1_marco0500_20261116T125952Z.mp4](videos/td3bc_uvf_seed1_marco0500_20261116T125952Z.mp4)
- [td3bc_uvf_seed1_marco1000_20261116T135236Z.mp4](videos/td3bc_uvf_seed1_marco1000_20261116T135236Z.mp4)
- [td3bc_uvf_seed1_marco1500_20261116T143922Z.mp4](videos/td3bc_uvf_seed1_marco1500_20261116T143922Z.mp4)
- [td3bc_uvf_seed1_marco1900_20261116T151328Z.mp4](videos/td3bc_uvf_seed1_marco1900_20261116T151328Z.mp4)
- [td3bc_uvf_seed2_marco0000_20261117T042741Z.mp4](videos/td3bc_uvf_seed2_marco0000_20261117T042741Z.mp4)
- [td3bc_uvf_seed2_marco0250_20261117T045104Z.mp4](videos/td3bc_uvf_seed2_marco0250_20261117T045104Z.mp4)
- [td3bc_uvf_seed2_marco0500_20261117T051544Z.mp4](videos/td3bc_uvf_seed2_marco0500_20261117T051544Z.mp4)
- [td3bc_uvf_seed2_marco1000_20261117T055853Z.mp4](videos/td3bc_uvf_seed2_marco1000_20261117T055853Z.mp4)
- [td3bc_uvf_seed2_marco1500_20261117T065009Z.mp4](videos/td3bc_uvf_seed2_marco1500_20261117T065009Z.mp4)
- [td3bc_uvf_seed2_marco1900_20261117T072406Z.mp4](videos/td3bc_uvf_seed2_marco1900_20261117T072406Z.mp4)

## Coleta automática

- Verifica o progresso a cada 30 segundos; gera nova fotografia a cada 100 episódios, nova avaliação, mudança de execução ou estado.
- Vídeos contínuos de 20 segundos nos marcos 0/250/500/1000/1500/1900 de cada execução, quando observados com processo ativo.
- Marco 0 significa primeiro clipe disponível a partir do início da coleta, não episódio zero do treinamento.
- Não preenche marcos perdidos com gravações retroativas. Episódios reais no início/fim constam dos metadados.
- Agendamento não seleciona sucessos; as observações podem registrar falhas.
- Ferramentas rodam com prioridade baixa; receptor só recebe multicast e nunca abre a porta de comandos.
- Dados e figuras ficam em coletas datadas com manifesto SHA-256. Fontes científicas ficam intactas.
- Estatísticas finais separam execuções interrompidas por guarda e exigem horizontes comparáveis.
- Ao encerrar a campanha, gera pacote documental ZIP com manifesto e SHA-256; checkpoints vêm da exportação oficial separada.
- Se Windows/WSL encerrar, o coletor também para. Após retomada, executar REINICIAR_COLETA.ps1.

Estado: `estado_coletor.json`; registros: `coletor.log` e `coletor.stderr.log`.
