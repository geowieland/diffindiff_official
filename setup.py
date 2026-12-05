from setuptools import setup, find_packages
import os

def read_README():
    with open(os.path.join(os.path.dirname(__file__), 'README.md'), encoding='utf-8') as f:
        return f.read()
    
setup(
    name='diffindiff',
    version='2.5.11',
    description='diffindiff: Python library for convenient Difference-in-Differences analyses',
    
    packages=find_packages(where="src", include=[
        "diffindiff",
        "diffindiff.*",
    ]),
    package_dir={"": "src"},
    package_data={
        'diffindiff': [
            'tests/data/**/*',
            'tests/data/*',
            'examples/data/**/*',
            'examples/data/*',
        ],
    },
    include_package_data=False,

    long_description=read_README(),
    long_description_content_type='text/markdown',
    author='Thomas Wieland',
    author_email='geowieland@googlemail.com',
    license_files=["LICENSE"],

    install_requires=[
        'pandas',
        'numpy',
        'statsmodels>=0.14.5',
        'scipy>=1.17',
        'scikit-learn',
        'openpyxl',
        'matplotlib',
        'patsy',
    ],
    extras_require={
        "optional": [
        'lightgbm',
        'xgboost',
        ]
    },
    test_suite='tests',
)