from setuptools import find_packages, setup
import os
from glob import glob

package_name = 'control'

setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        # ament index
        ('share/ament_index/resource_index/packages',
         [os.path.join('resource', package_name)]),

        # package.xml
        (os.path.join('share', package_name), ['package.xml']),

        # launch files
        (os.path.join('share', package_name, 'launch'),
         glob(os.path.join('launch', '*.launch.py'))),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='usuario',
    maintainer_email='iedo@uji.es',
    description='Control package for pez and blueboat',
    license='TODO: License declaration',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'joystick = control.joystick:main',
            'server_sim_blueboat = control.server_sim_blueboat:main',
            'server_sim_pez = control.server_sim_pez:main',
            'follow_fish_controller = control.follow_fish_controller:main',
            'follow_blueboat_controller = control.follow_blueboat_controller:main',
        ],
    },
)
