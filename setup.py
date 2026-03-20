"""Package setup for HS Code Classifier."""

from setuptools import find_packages, setup

with open("README.md", "r", encoding="utf-8") as f:
    long_description = f.read()

with open("requirements.txt", "r", encoding="utf-8") as f:
    requirements = [
        line.strip()
        for line in f
        if line.strip() and not line.startswith("#")
    ]

setup(
    name="hs-code-classifier",
    version="1.0.0",
    author="Shahin Hasanov",
    author_email="shahin@example.com",
    description="ML-powered Harmonized System (HS) code classification from goods descriptions",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/shahinhasanov/hs-code-classifier",
    package_dir={"": "src"},
    packages=find_packages(where="src"),
    python_requires=">=3.9",
    install_requires=[
        req for req in requirements
        if not any(req.startswith(dev) for dev in ["pytest", "flake8"])
    ],
    extras_require={
        "dev": [
            "pytest>=7.3.0",
            "flake8>=6.0.0",
            "black>=23.0.0",
            "isort>=5.12.0",
        ],
    },
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Developers",
        "Intended Audience :: Science/Research",
        "License :: OSI Approved :: MIT License",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Programming Language :: Python :: 3.12",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "Topic :: Office/Business :: Financial",
    ],
    entry_points={
        "console_scripts": [
            "hs-train=classifier.training:main",
        ],
    },
)
