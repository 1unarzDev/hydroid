from setuptools import setup

package_name = "hydroid_ros"

setup(
    name=package_name,
    version="0.0.1",
    packages=[package_name],
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
        ("share/" + package_name + "/launch", ["launch/hydroid.launch.py"]),
    ],
    install_requires=["setuptools", "numpy", "pyyaml"],
    zip_safe=True,
    description="ROS 2 adapter for hydroid_research.core",
    license="Proprietary",
    entry_points={
        "console_scripts": [
            "card_node = hydroid_ros.card_node:main",
            "ingest_node = hydroid_ros.ingest_node:main",
            "recommend_node = hydroid_ros.recommend_node:main",
        ],
    },
)
