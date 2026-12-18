<a id="readme-top"></a>

<!-- PROJECT SHIELDS -->
<div align="center">

[![Contributors][contributors-shield]][contributors-url]
[![Forks][forks-shield]][forks-url]
[![Stargazers][stars-shield]][stars-url]
[![Issues][issues-shield]][issues-url]
[![License: MIT][license-shield]][license-url]
[![LinkedIn][linkedin-shield]][linkedin-url]

</div>

<!-- PROJECT HEADER -->
<br />
<div align="center">
  <h1>Whisper Transcriber</h1>

  <p>
    <strong>Ditado por voz e assistente local-first para Linux, Windows e macOS — transcreve fala com Whisper, responde perguntas com LLM local (ou Gemini opcional) e fala com Piper TTS, com glossário para PT-BR e termos técnicos.</strong>
  </p>

  <p>
    <a href="#sobre-o-projeto">Sobre</a>
    &middot;
    <a href="#demonstracao">Demonstração</a>
    &middot;
    <a href="#tecnologias">Tecnologias</a>
    &middot;
    <a href="#como-comecar">Como Começar</a>
    &middot;
    <a href="#uso">Uso</a>
    &middot;
    <a href="#estrutura-do-projeto">Estrutura</a>
  </p>

  <br />

  <!-- SLIDESHOW DE DEMONSTRAÇÃO -->
  <p>
    <img src="docs/guides/images/demo-slideshow.gif" alt="Slideshow demonstrando o Whisper Transcriber em funcionamento: ditado, modo Ask, reescrita, histórico SQLite e configurações" width="820" />
  </p>
  <p>
    <sub>Ditado em tempo real &middot; Modo Ask (LLM local / Gemini) &middot; Reescrita com Undo &middot; Histórico SQLite (FTS5) &middot; Configurações unificadas</sub>
  </p>
</div>

<!-- TABLE OF CONTENTS -->
<details>
  <summary><strong>Sumário</strong></summary>
  <ol>
    <li>
      <a href="#sobre-o-projeto">Sobre o Projeto</a>
      <ul>
        <li><a href="#demonstracao">Demonstração das Funcionalidades</a></li>
        <li><a href="#tecnologias">Tecnologias</a></li>
      </ul>
    </li>
    <li>
      <a href="#como-comecar">Como Começar</a>
      <ul>
        <li><a href="#pre-requisitos">Pré-requisitos</a></li>
        <li><a href="#instalacao">Instalação</a></li>
        <li><a href="#variaveis-de-ambiente">Variáveis de Ambiente</a></li>
      </ul>
    </li>
    <li><a href="#uso">Uso</a></li>
    <li><a href="#configuracao-e-privacidade">Configuração e Privacidade</a></li>
    <li><a href="#desenvolvimento">Desenvolvimento</a></li>
    <li><a href="#estrutura-do-projeto">Estrutura do Projeto</a></li>
    <li><a href="#contribuindo">Contribuindo</a></li>
    <li><a href="#licenca">Licença</a></li>
    <li><a href="#contato">Contato</a></li>
  </ol>
</details>

---

## Sobre o Projeto

O **Whisper Transcriber** transforma fala em texto diretamente na aplicação em foco e responde perguntas faladas com execução **local-first**. A transcrição roda localmente via `faster-whisper` (CTranslate2) com pós-processamento por glossário (`hotwords.txt`) voltado para português brasileiro e vocabulário técnico. As perguntas (**modo Ask**) e reescritas usam um modelo local em GGUF (`Qwen3.5-2B` via `llama-cpp-python` por padrão) ou, opcionalmente, o Gemini como alternativa em nuvem — podendo falar a resposta em voz alta através do **Piper TTS**.

Por baixo dos panos, o `runtime.py` atua como raiz de composição: lê configurações tipadas em TOML, seleciona os adaptadores específicos de cada sistema operacional (clipboard, injeção de texto, atalhos globais, notificações, autostart e IPC autenticado por Unix socket ou Windows named pipe) e coordena o controlador de sessões com cancelamento seguro e interface Tkinter fora da thread de rede. O histórico é salvo localmente em **SQLite** com busca **FTS5** (ou fallback `LIKE` sem acentuação) e modo anônimo por sessão.

<a id="demonstracao"></a>

### Demonstração das Funcionalidades

Clique em qualquer captura abaixo para visualizar em tamanho completo:

| Ditado em tempo real | Modo Ask (respostas por voz) |
| :---: | :---: |
| [![Popup em modo ditado](docs/guides/images/popup.png)](docs/guides/images/popup.png)<br /><sub>Captura com waveform ao vivo, glossário PT-BR e cola automática</sub> | [![Popup em modo Ask](docs/guides/images/popup-ask.png)](docs/guides/images/popup-ask.png)<br /><sub>Resposta com LLM local (offline) ou Gemini e fala opcional via Piper</sub> |

| Reescrita com Undo | Histórico local (SQLite + FTS5) |
| :---: | :---: |
| [![Popup após reescrita](docs/guides/images/popup-rewrite.png)](docs/guides/images/popup-rewrite.png)<br /><sub>Refinamento do texto ditado com troca dinâmica de modelo e botão Undo</sub> | [![Janela de histórico](docs/guides/images/history.png)](docs/guides/images/history.png)<br /><sub>Busca incremental sem acentos, cópia em 1 clique e exclusão</sub> |

<details>
  <summary><strong>Ver janela de Configurações</strong></summary>
  <br />
  <div align="center">
    <img src="docs/guides/images/settings.png" alt="Janela de configurações do Whisper Transcriber" width="600" />
    <p><sub>Seleção de modelos Whisper e LLM, microfone, modo de saída, resposta por voz, cotas Gemini e atalhos globais.</sub></p>
  </div>
</details>

<a id="tecnologias"></a>

### Tecnologias

- [![Python][python-shield]][python-url]
- [![uv][uv-shield]][uv-url]
- [![Faster Whisper][whisper-shield]][whisper-url]
- [![SQLite][sqlite-shield]][sqlite-url]
- [![Ruff][ruff-shield]][ruff-url]
- [![MyPy][mypy-shield]][mypy-url]
- [![pytest][pytest-shield]][pytest-url]

Principais bibliotecas e integrações opcionais: `ctranslate2`, `sounddevice`, `numpy`, `pillow`, `pynput`, `pystray`, `pyperclip`, `llama-cpp-python` (LLM local), `piper-tts` (TTS offline, GPL-3.0-or-later) e `google-genai` (Gemini opcional em nuvem).

<p align="right">(<a href="#readme-top">voltar ao topo</a>)</p>

---

## Como Começar

<a id="pre-requisitos"></a>

### Pré-requisitos

- **Python 3.12** gerenciado com [uv](https://docs.astral.sh/uv/).
- **Sistema operacional:** Linux (X11 ou Wayland), Windows 11 x64, ou macOS 14+ em Apple Silicon *(suporte a macOS é experimental e ainda sem validação manual registrada em hardware)*.
- **Microfone** para ditado e **alto-falante/fone** para respostas faladas.
- **CPU** é suportada por padrão; aceleração por **GPU** depende do backend instalado e do driver.

<a id="instalacao"></a>

### Instalação

```bash
git clone https://github.com/alissonpef/whisper_transcriber.git
cd whisper_transcriber

# Instala dependências travadas pelo lockfile
uv sync --locked

# Diagnostica ambiente, áudio, modelos e backends do SO
uv run wt doctor
```

> **Windows:** utilize `uv run wt`, pois `wt` no `PATH` pode resolver para o Windows Terminal. Para dependências de desktop, instaladores por SO e wheels opcionais de GPU (CUDA/Metal), consulte o [guia de configuração de desktop](docs/guides/desktop-setup.md).

Recursos opcionais (extras):

```bash
# Síntese de voz offline com Piper TTS (pt_BR-faber-medium)
uv sync --locked --extra tts
uv run wt tts download

# LLM local (llama.cpp) e/ou Gemini em nuvem
uv sync --locked --extra llm --extra cloud --extra tts
```

Para manter múltiplos extras instalados, combine-os no mesmo comando `uv sync`. Para instalar o wheel do `llama-cpp-python` com suporte a CUDA ou Metal, siga o [guia de desktop](docs/guides/desktop-setup.md).

<a id="variaveis-de-ambiente"></a>

### Variáveis de Ambiente

A aplicação lê variáveis diretamente do ambiente do processo (não carrega `.env` automaticamente). O arquivo [`.env.example`](.env.example) documenta todas as opções:

| Variável | Descrição | Obrigatória |
| :--- | :--- | :--- |
| `GEMINI_API_KEY` | Chave principal para habilitar o Gemini (requer `--extra cloud`). | Não |
| `GOOGLE_API_KEY` / `GEMINI_API_KEYS` / `GEMINI_API_KEY_1` | Chaves adicionais opcionais para rotação de cota do Gemini. | Não |
| `WHISPER_MODEL` / `WHISPER_DEVICE` / `WHISPER_COMPUTE_TYPE` | Sobrescreve configurações da seção `[stt]` (compatibilidade legada). | Não |
| `HF_HOME` / `HF_HUB_CACHE` / `HF_HUB_OFFLINE` | Controla diretório de cache e modo offline do Hugging Face. | Não |
| `HF_HUB_DISABLE_TELEMETRY` | Desativa telemetria do Hugging Face Hub. | Não |
| `WT_CUDA_DLL_DIRS` / `WT_LLAMA_PATH` | Usadas apenas nos testes de integração GPU opt-in. | Não |

<p align="right">(<a href="#readme-top">voltar ao topo</a>)</p>

---

## Uso

```bash
# Inicia o aplicativo na bandeja/popup
uv run wt run

# Executa 100% offline usando modelos já em cache
uv run wt run --offline

# Diagnóstico em JSON, configuração e logs
uv run wt doctor --json
uv run wt config init
uv run wt config path
uv run wt logs --tail 50
uv run wt --help
```

### Atalhos padrão

| Ação | Atalho padrão | Resultado |
| :--- | :--- | :--- |
| **Ditar** | `Ctrl+Alt+Space` | Inicia ou encerra o ditado e cola o texto no app em foco. |
| **Ask** | `Ctrl+Alt+P` | Grava uma pergunta e gera resposta escrita (e falada, se ativo). |
| **Ask com clipboard** | `Ctrl+Alt+C` | Inclui o conteúdo atual do clipboard no contexto da pergunta. |
| **Cancelar** | `Esc` (no popup) | Cancela a gravação ou interrompe geração e fala. |
| **Histórico** | `Ctrl+H` | Abre a janela de histórico local (SQLite + FTS5). |

O seletor de modo no topo do popup controla o botão **Record**. As configurações são aplicadas ao reiniciar — exceto o modelo de reescrita, que pode ser trocado em tempo real. Se a janela em foco não aceitar colagem, o aplicativo copia o texto para o clipboard e exibe uma notificação.

### Gatilhos externos, histórico e autostart

```bash
# Disparo via atalhos do sistema operacional (IPC autenticado)
uv run wt trigger dictate
uv run wt trigger ask
uv run wt trigger ask-clipboard
uv run wt trigger cancel
uv run wt trigger ping

# Busca, listagem e exclusão no histórico
uv run wt history --help

# Validação do glossário técnico
uv run wt glossary check

# Gerenciar inicialização automática com o login
uv run wt autostart enable
uv run wt autostart status
uv run wt autostart disable
```

<p align="right">(<a href="#readme-top">voltar ao topo</a>)</p>

---

## Configuração e Privacidade

- Os valores padrão e opções válidas estão em [`configs/config.example.toml`](configs/config.example.toml).
- Copie [`configs/hotwords.example.txt`](configs/hotwords.example.txt) para o diretório exibido por `uv run wt config path`, com o nome `hotwords.txt`, e valide com `uv run wt glossary check`.
- O áudio capturado permanece apenas em memória durante o uso.
- O histórico é salvo em **SQLite local** e os logs **excluem texto transcrito** por padrão. O modo anônimo (*Incognito*) impede que as sessões seguintes sejam gravadas no histórico.
- A política padrão impede o envio do conteúdo do clipboard ao Gemini. Ao ativar o modo em nuvem, revise os [termos de serviço do Gemini](https://aistudio.google.com/docs/terms) antes de enviar dados sensíveis.
- **Modelos padrão:** Whisper (conversões do Hugging Face), LLM local `Qwen3.5-2B GGUF` e voz Piper `pt_BR-faber-medium`. Consulte [fontes de modelos e datasets](docs/guides/models-and-data.md) para licenças, downloads e uso offline.

<p align="right">(<a href="#readme-top">voltar ao topo</a>)</p>

---

## Desenvolvimento

```bash
uv sync --locked
uv run poe format
uv run poe check

# Hooks de pre-commit e mensagem de commit
uvx pre-commit install --hook-type pre-commit --hook-type commit-msg
uvx pre-commit run --all-files
```

As tarefas individuais do `poe` são: `lint`, `typecheck`, `test` e `audit` (`vulture`, `deptry`, `pip-audit`). A suíte padrão ignora downloads de modelos, GPU, desktop real e testes legados; execute-os explicitamente em um host compatível (ex.: `uv run pytest -m "slow and not gpu"` após instalar `--extra tts`).

Para benchmarks:

```bash
uv sync --locked --group bench
uv run poe bench --help
```

<p align="right">(<a href="#readme-top">voltar ao topo</a>)</p>

---

## Estrutura do Projeto

```text
├── src/whisper_transcriber/   # CLI, backends de SO, pipelines de áudio/STT/LLM/TTS, histórico e UI
│   ├── audio/                 # Captura, endpointing, segmentação e playback
│   ├── bench/                 # Ferramentas de benchmark (não importadas pelo app)
│   ├── desktop/               # Portas e adaptadores para Linux, Windows e macOS
│   ├── history/               # Armazenamento SQLite e busca FTS5/LIKE
│   ├── llm/                   # Roteamento local/Gemini, privacidade, prompts e cotas
│   ├── pipelines/             # Fluxos de ditado e Ask
│   ├── stt/                   # faster-whisper, glossário e pós-processamento
│   ├── tts/                   # Integração Piper TTS
│   └── ui/                    # Popup, Histórico, Configurações, tema e tray
├── tests/                     # Testes unitários, integração, fixtures e snapshot legado v1
├── configs/                   # config.example.toml e hotwords.example.txt
├── scripts/                   # Scripts de instalação e execução por SO
├── docs/                      # Arquitetura, ADRs e guias de configuração/modelos
│   └── guides/images/         # Capturas de tela e slideshow GIF da demonstração
├── AGENTS.md                  # Regras e contexto do repositório para agentes de IA
├── CLAUDE.md                  # Referência a AGENTS.md para Claude Code
├── .env.example               # Exemplo de variáveis de ambiente
├── SECURITY.md                # Política de reporte de segurança
├── LICENSE                    # Licença MIT
└── README.md                  # Documentação do projeto
```

### Configuração de Agentes (Antigravity & Claude Code)

- **Antigravity (AGY):** descobre `AGENTS.md` automaticamente.
- **Claude Code:** lê `CLAUDE.md` (`@AGENTS.md`) automaticamente.

<p align="right">(<a href="#readme-top">voltar ao topo</a>)</p>

---

## Contribuindo

Contribuições são bem-vindas! Siga o fluxo abaixo:

1. Faça um fork do projeto
2. Crie sua branch de feature (`git checkout -b feature/sua-feature`)
3. Rode `uv run poe check` para garantir que lint, tipos, testes e auditoria passam
4. Faça o commit das alterações em inglês (`git commit -m 'feat: add xyz support'`)
5. Envie para a branch (`git push origin feature/sua-feature`)
6. Abra um **Pull Request**

### Contribuidores

<a href="https://github.com/alissonpef/whisper_transcriber/graphs/contributors">
  <img src="https://contrib.rocks/image?repo=alissonpef/whisper_transcriber" alt="Contribuidores do projeto" />
</a>

<p align="right">(<a href="#readme-top">voltar ao topo</a>)</p>

---

## Licença

O código do projeto é distribuído sob a licença **MIT**. Veja [`LICENSE`](LICENSE) para mais detalhes.

> **Nota sobre dependências opcionais:** o **Piper TTS** possui licença **GPL-3.0-or-later**. Revise as obrigações de distribuição antes de empacotá-lo junto ao aplicativo. Modelos e datasets seguem seus próprios termos — consulte [fontes de modelos e datasets](docs/guides/models-and-data.md) e [política de segurança](SECURITY.md).

<p align="right">(<a href="#readme-top">voltar ao topo</a>)</p>

---

## Contato

**Álisson Pereira Ferreira**

- Email: [alissonpef@gmail.com](mailto:alissonpef@gmail.com)
- LinkedIn: [linkedin.com/in/alisson-pereira-ferreira](https://www.linkedin.com/in/alisson-pereira-ferreira/)
- GitHub: [@alissonpef](https://github.com/alissonpef)

Repositório: [https://github.com/alissonpef/whisper_transcriber](https://github.com/alissonpef/whisper_transcriber)

<p align="right">(<a href="#readme-top">voltar ao topo</a>)</p>

---

Feito com ❤️ por **Alisson Pereira**.

<!-- MARKDOWN SHIELDS & URL REFERENCES -->

[contributors-shield]: https://img.shields.io/github/contributors/alissonpef/whisper_transcriber.svg?style=for-the-badge
[contributors-url]: https://github.com/alissonpef/whisper_transcriber/graphs/contributors
[forks-shield]: https://img.shields.io/github/forks/alissonpef/whisper_transcriber.svg?style=for-the-badge
[forks-url]: https://github.com/alissonpef/whisper_transcriber/network/members
[stars-shield]: https://img.shields.io/github/stars/alissonpef/whisper_transcriber.svg?style=for-the-badge
[stars-url]: https://github.com/alissonpef/whisper_transcriber/stargazers
[issues-shield]: https://img.shields.io/github/issues/alissonpef/whisper_transcriber.svg?style=for-the-badge
[issues-url]: https://github.com/alissonpef/whisper_transcriber/issues
[license-shield]: https://img.shields.io/badge/License-MIT-green.svg?style=for-the-badge
[license-url]: LICENSE
[linkedin-shield]: https://img.shields.io/badge/-LinkedIn-black.svg?style=for-the-badge&logo=linkedin&colorB=555
[linkedin-url]: https://www.linkedin.com/in/alisson-pereira-ferreira/
[python-shield]: https://img.shields.io/badge/Python-3.12-3776AB?style=for-the-badge&logo=python&logoColor=white
[python-url]: https://www.python.org/
[uv-shield]: https://img.shields.io/badge/uv-package%20manager-DE5FE9?style=for-the-badge&logo=uv&logoColor=white
[uv-url]: https://docs.astral.sh/uv/
[whisper-shield]: https://img.shields.io/badge/STT-faster--whisper-10A37F?style=for-the-badge
[whisper-url]: https://github.com/SYSTRAN/faster-whisper
[sqlite-shield]: https://img.shields.io/badge/SQLite-FTS5-003B57?style=for-the-badge&logo=sqlite&logoColor=white
[sqlite-url]: https://www.sqlite.org/
[ruff-shield]: https://img.shields.io/badge/Linter-Ruff-D7FF64?style=for-the-badge&logo=ruff&logoColor=black
[ruff-url]: https://docs.astral.sh/ruff/
[mypy-shield]: https://img.shields.io/badge/Types-MyPy-2A6DB2?style=for-the-badge
[mypy-url]: https://mypy-lang.org/
[pytest-shield]: https://img.shields.io/badge/Tests-pytest-0A9EDC?style=for-the-badge&logo=pytest&logoColor=white
[pytest-url]: https://docs.pytest.org/
