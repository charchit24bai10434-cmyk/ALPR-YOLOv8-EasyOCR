# Contributing

Thanks for your interest in contributing! Here's how to get started.

## Setup

```bash
git clone https://github.com/YOUR_USERNAME/ALPR-YOLOv8-EasyOCR.git
cd ALPR-YOLOv8-EasyOCR
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
```

## Running Tests

```bash
pytest tests/ -v
```

## Code Style

- Follow PEP 8
- Add docstrings to all public functions and classes
- Keep functions focused and under 50 lines where possible

## Pull Requests

1. Fork the repo
2. Create a branch: `git checkout -b feature/your-feature`
3. Commit with clear messages
4. Push and open a PR against `main`
