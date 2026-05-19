from setuptools import find_packages, setup

package_name = 'husky_namo_perception'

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
    description='Movable obstacle detection for Husky NAMO project.',
    license='Apache-2.0',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'color_obstacle_detector = '
            'husky_namo_perception.color_obstacle_detector_node:main',
        ],
    },
)
