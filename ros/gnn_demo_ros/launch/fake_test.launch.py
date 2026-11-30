"""Fake arms (no hardware) on the topics of topics_fake.yaml, with the fake taught poses.
Then, in a second terminal (interactive):
    ros2 run gnn_demo_ros skills --ros-args -p topics_file:=topics_fake.yaml -p poses_file:=taught_poses_fake.yaml
"""
from launch import LaunchDescription
from launch_ros.actions import Node


def generate_launch_description():
    return LaunchDescription([
        Node(package="gnn_demo_ros", executable="fake_arms", name="gnn_demo_fake_arms", output="screen",
             parameters=[{"topics_file": "topics_fake.yaml", "poses_file": "taught_poses_fake.yaml"}]),
    ])
