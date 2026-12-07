#!/usr/bin/env bash
set -e

export RTSP_URL="rtsp://USER:PASSWORT@<KAMERA-IP>:554/stream1"
export MQTT_HOST="<BROKER-IP>"
export MQTT_PORT="1883"
export MQTT_TOPIC_STATE="iot/Eselstall/FohlenErkannt"
export MQTT_TOPIC_EVENT="iot/Eselstall/FohlenErkannt/Event"
export MQTT_TOPIC_STATUS="iot/Eselstall/Status"

exec ~/fohlen-env/bin/python ~/fohlen-alarm-github/fohlen_alarm_gui.py
