"""Launch the card server and the recommendation stub: ros2 launch hydroid_ros hydroid_research.launch.py card_path:=card.yaml"""
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    card = LaunchConfiguration("card_path")
    return LaunchDescription([
        DeclareLaunchArgument("card_path"),
        Node(package="hydroid_ros", executable="card_node", parameters=[{"card_path": card}]),
        Node(package="hydroid_ros", executable="recommend_node"),
    ])
