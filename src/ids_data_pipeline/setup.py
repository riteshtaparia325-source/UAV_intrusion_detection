from setuptools import find_packages, setup

package_name = 'ids_data_pipeline'

setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='ritesh',
    maintainer_email='riteshtaparia325@gmail.com',
    description='TODO: Package description',
    license='TODO: License declaration',
    extras_require={
        'test': [
            'pytest',
        ],
    },
                entry_points={
        'console_scripts': [
            'data_logger = ids_data_pipeline.data_logger:main',
            'attack_injector = ids_data_pipeline.attack_injector:main',
            'live_ids_detector = ids_data_pipeline.live_ids_detector:main',
            'mitigation_node = ids_data_pipeline.mitigation_node:main',
        ],
    },
)
