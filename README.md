# IIT KGP Capstone Projects

This repository contains five terminal-based capstone projects developed with Python and large language models. Each project is self-contained and includes source code, setup instructions, implementation notes, and a report.

## Projects

| Project | Description | Models and tools |
|---|---|---|
| [CS01 - CV Creation using LLMs](Capstone_Project-CS01/) | Creates and tailors ATS-friendly CVs from profile documents, with an interactive review workflow. | Ollama, Groq, OpenAI, Hugging Face, DOCX, PDF |
| [CS02 - CV Sorting using LLMs](Capstone_Project-CS02/) | Extracts and ranks candidate CVs against a job description and produces a ranked JSON report. | Ollama, Groq, OpenAI, Hugging Face |
| [CS03 - Advertisement Creator](Capstone_Project-CS03/) | Enhances ad text, generates campaign imagery, and composites text and logos into the final image. | Hugging Face diffusion models, Pillow, LLM providers |
| [CS04 - Multimodal Medical Assistant](Capstone_Project-CS04/) | Combines medical image analysis and patient text processing in an interactive terminal conversation. | Ollama vision models, Groq/OpenAI/Hugging Face text models |
| [CS05 - Sports Commentator](Capstone_Project-CS05/) | Extracts video frames, describes the action, and generates timestamped sports commentary. | Groq vision/text models, OpenCV, optional TimeSformer |

## Repository structure

```text
.
├── Capstone_Project-CS01/
├── Capstone_Project-CS02/
├── Capstone_Project-CS03/
├── Capstone_Project-CS04/
├── Capstone_Project-CS05/
```

Each project uses the following layout:

```text
Capstone_Project-CSXX/
├── Codebase/                 # Python source code and execution instructions
├── Report/                   # Project report
├── IMPLEMENTATION_GUIDE.md   # Detailed implementation documentation
├── README.md                 # Project-specific setup and usage guide
└── requirements.txt          # Python dependencies
```

## Requirements

- Python 3.12 or newer
- `pip` and `venv`
- Provider credentials or local model software where required
- Optional tools for specific projects, such as Ollama, OpenCV, and Hugging Face access

## Quick start

1. Clone the repository:

   ```bash
   git clone https://github.com/kumar2901/capstone-iitkgp.git
   cd capstone-iitkgp
   ```

2. Choose a project and create an isolated environment:

   ```bash
   cd Capstone_Project-CS01
   python3 -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   ```

3. Follow the selected project's README and `IMPLEMENTATION_GUIDE.md` for inputs, API keys, commands, and outputs.

To keep one environment per project, deactivate it before changing projects, then repeat the setup:

```bash
deactivate
cd ../Capstone_Project-CS02
```

## API keys

Projects that use hosted models may require one or more environment variables:

```bash
export GROQ_API_KEY="<groq-api-key>"
export OPENAI_API_KEY="<openai-api-key>"
export HUGGINGFACEHUB_API_TOKEN="<hugging-face-token>"
```

Do not commit API keys, `.env` files, credentials, or personal input data. Prefer environment variables and revoke any key that has been exposed.

Each project README documents the providers and environment variables it supports.

## Running and testing

Run all commands from the relevant project's `Codebase/` directory unless the project guide specifies otherwise. Generated files are generally written to a local `output/` directory.

To run the optional offline tests in a project:

```bash
cd Capstone_Project-CS01
pytest -q
```

Repeat the test command in the project directory you are working on.

## Project documentation

- [CS01 README](Capstone_Project-CS01/README.md)
- [CS02 README](Capstone_Project-CS02/README.md)
- [CS03 README](Capstone_Project-CS03/README.md)
- [CS04 README](Capstone_Project-CS04/README.md)
- [CS05 README](Capstone_Project-CS05/README.md)

## Medical assistant notice

CS04 is an educational project and does not provide medical diagnosis or replace a healthcare professional. Test it only with synthetic or properly de-identified data.
