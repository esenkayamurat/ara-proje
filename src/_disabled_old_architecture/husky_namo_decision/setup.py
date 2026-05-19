from setuptools import find_packages, setup

package_name = 'husky_namo_decision'

setup(
    name=package_name,
    version='0.1.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='Murat Esenkaya',
    maintainer_email='murat@example.com',
    description='Decision layer for the Husky NAMO project.',
    license='Apache-2.0',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'decision_node = husky_namo_decision.decision_node:main',
            'pre_push_planner_node = husky_namo_decision.pre_push_planner_node:main',
        ],
    },
)