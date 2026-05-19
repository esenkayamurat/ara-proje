from setuptools import find_packages, setup

package_name = 'husky_namo_plan_monitor'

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
    description='Plan difference monitor for the simplified Husky NAMO architecture.',
    license='Apache-2.0',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'plan_monitor_node = husky_namo_plan_monitor.plan_monitor_node:main',
        ],
    },
)