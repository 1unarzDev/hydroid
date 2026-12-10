from glob import glob

from setuptools import find_packages, setup

package_name = 'hydroid'

setup(
    name=package_name,
    version='0.1.0',
    packages=find_packages(include=['hydroid', 'hydroid.*']),
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml', 'help.yaml']),
        ('share/' + package_name + '/launch', glob('launch/*.launch.py')),
        *[(f'share/{package_name}/descriptions/{d.split("/")[-2]}', glob(d + '*'))
          for d in glob('descriptions/*/')],
    ],
    install_requires=['setuptools', 'numpy', 'scipy', 'pyyaml'],   # the core; ROS, curses, jax are optional, imported lazily
    zip_safe=True,
    maintainer='1unarzDev',
    maintainer_email='lunarzdev@outlook.com',
    description='Characterize a boat or sub and fix its drift',
    license='GPL-3.0',
    entry_points={'console_scripts': ['hydroid = hydroid.cli:main']},
)
