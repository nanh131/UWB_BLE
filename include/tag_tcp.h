#pragma once
#include <Arduino.h>

#if UWB_IS_TAG
void tagTcpBegin();           // call on Tag after successful UWB init
void tagTcpCapturePoll();     // call in SAME task as uwbLoop(); must never block
void tagTcpStatusPoll();      // brief Serial status
#endif
