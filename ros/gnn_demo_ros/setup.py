from glob import glob

from setuptools import setup

package_name = "gnn_demo_ros"

setup(
    name=package_name,
    version="0.1.0",
    packages=[package_name],
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml", "README.md"]),
        ("share/" + package_name + "/config", glob("config/*.yaml")),
        ("share/" + package_name + "/launch", glob("launch/*.py")),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="longhoribiman",
    maintainer_email="noreply@example.com",
    description="m3d4 offline plan + taught poses on two FR3s",
    license="Proprietary",
    tests_require=["pytest"],
    entry_points={
        "console_scripts": [
            "calibrate = gnn_demo_ros.calibrate_node:main",
            "skills = gnn_demo_ros.skills_node:main",
            "fake_arms = gnn_demo_ros.fake_arms_node:main",
            "export_plan = gnn_demo_ros.export_plan:main",
            "fake_poses = gnn_demo_ros.fake_poses:main",
        ],
    },
)
