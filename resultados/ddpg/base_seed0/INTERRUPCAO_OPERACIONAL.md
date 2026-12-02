# Etapa 24D — interrupção operacional do piloto DDPG

- Estado: **STOPPED_BY_REQUEST** (decisão operacional do usuário por tempo de execução excessivo).
- **Não** é disparo de guarda científica nem reprovação do DDPG. O "NAO_APROVADO" em `results/report.md`
  é a saída mecânica do gerador para um piloto incompleto (P1 exige 200 episódios); não deve ser lido como veredito.
- Parada solicitada: 2026-11-13T14:25:56Z via `bash scripts/stage24c_ddpg.sh stop --pilot` (mecanismo oficial).
- Concluída: 2026-11-13T14:26:04Z, na fronteira do episódio 107 (nenhum episódio truncado).
- Execução ativa: `pilot_ddpg_base_seed0` — 107/200 episódios, 28.085 passos, 27.830 atualizações (= passos − 255).
- Guarda: 0 eventos; Q médio dos últimos 20 episódios 5,147 (limite 11,98494).
- `pilot_ddpg_uvf_seed0`: não iniciada.
- Checkpoint retomável: `runs/pilot_ddpg_base_seed0/checkpoints/safe_stop_episode_0107.pt`
  (íntegro, fronteira de episódio, com replay buffer, RNG e estado da guarda).
- Pacote parcial: `results_stage24c_pilot_20261113_112623.zip`
  (SHA-256 04daa134cdbee9da47cf37078737da96a04d37c326355ca56b1a5ae88c4b9f55).
- Retomada futura (não executada): `bash scripts/stage24c_ddpg.sh resume --pilot` — 0 episódios a refazer.
- Campanha de 12.000 episódios: bloqueada (6 perfis com `execution_authorized=false`).
