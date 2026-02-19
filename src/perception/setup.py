from setuptools import find_packages, setup
import os
from glob import glob


package_name = 'perception'

setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        (os.path.join('share', package_name, 'videos'), glob('videos/*')),
        (os.path.join('share', package_name, 'models', 'kpts_pez'), glob('models/kpts_pez/*.pt')),
        (os.path.join('share', package_name, 'models', 'det_pez'), glob('models/det_pez/*.pt')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='inesperez03',
    maintainer_email='iedo@uji.es',
    description='TODO: Package description',
    license='TODO: License declaration',
    extras_require={
        'test': [
            'pytest',
        ],
    },
	entry_points={
	    'console_scripts': [
		'publisher_video = perception.publisher_video:main',
        'detect_pez = perception.detect_pez:main',
        'tf_from_world_ned = perception.tf_from_world_ned:main'
	    ],
	},

)
