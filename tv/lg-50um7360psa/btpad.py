#!/usr/bin/python
# -*- coding: utf-8 -*-
"""Pair Bluetooth gamepads with an LG webOS 4 TV, using the TV's own HID host.

webOS 4 ships a Bluetooth stack with a HID host (it is how the Magic Remote connects) but no
screen to pair anything other than remotes and speakers. This drives the same service over the
Luna bus. A connected pad comes out of /dev/uhid as a normal /dev/input/event* device.

Runs on the TV as root with its stock Python 2.7:

    btpad.py scan                 list nearby devices (put the pad in pairing mode first)
    btpad.py pair <address>       pair and connect
    btpad.py connect <address>    connect a pad that is already paired
    btpad.py status               paired devices and the Bluetooth pads the kernel sees
    btpad.py test                 print what a connected pad sends (Ctrl+C stops)
    btpad.py forget <address>     unpair
"""
from __future__ import print_function

import errno
import json
import os
import re
import select
import struct
import subprocess
import sys
import time

BUS = 'luna://com.webos.service.bluetooth2'
SCAN_SECONDS = 15
EVENT = struct.Struct('llHHi')
EV_KEY, EV_ABS = 1, 3
MAC = re.compile(r'^([0-9a-f]{2}:){5}[0-9a-f]{2}$')


def call(method, params=None, timeout_ms=8000):
    """One request, one reply. luna-send prints nothing unless stdin is already at EOF."""
    with open(os.devnull) as null:
        proc = subprocess.Popen(
            ['luna-send', '-w', str(timeout_ms), '-n', '1', BUS + method, json.dumps(params or {})],
            stdin=null, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        out = proc.communicate()[0].strip()
    if not out:
        return {'returnValue': False, 'errorText': 'no reply from the TV'}
    return json.loads(out)


def check(reply, what):
    if not reply.get('returnValue'):
        sys.exit('%s failed: %s (%s)' % (what, reply.get('errorText'), reply.get('errorCode')))
    return reply


def devices():
    return check(call('/device/getStatus'), 'device list').get('devices', [])


def find_device(address):
    for device in devices():
        if device['address'].lower() == address:
            return device
    return None


def kind(device):
    """What the class of device says. 0x05 is the peripheral major class (HID)."""
    cod = device.get('classOfDevice', 0)
    if (cod >> 8) & 0x1f != 5:
        return ''
    return {1: 'joystick', 2: 'GAMEPAD', 3: 'remote'}.get((cod >> 2) & 0x0f, 'HID')


def show(device):
    flags = [word for word in (kind(device), 'paired' if device.get('paired') else '') if word]
    print('%s  %-5s  %s  %s' % (device['address'], device.get('typeOfDevice', ''),
                                (device.get('name') or '(no name)').encode('utf-8'),
                                ' '.join(flags)))


def scan():
    check(call('/adapter/startDiscovery'), 'scan')
    seen = {}
    end = time.time() + SCAN_SECONDS
    print('Scanning for %d seconds...' % SCAN_SECONDS)
    try:
        while time.time() < end:
            time.sleep(2)
            for device in devices():
                # The name often arrives after the address.
                key = (device.get('name'), device.get('paired'))
                if seen.get(device['address']) != key:
                    seen[device['address']] = key
                    show(device)
                    sys.stdout.flush()
    finally:
        call('/adapter/cancelDiscovery')


def stream(method, params, seconds):
    """Replies of a subscription, as they come. A pty keeps luna-send from buffering them."""
    master, slave = os.openpty()
    null = open(os.devnull)
    proc = subprocess.Popen(
        ['luna-send', '-w', str(seconds * 1000), '-n', '50', BUS + method, json.dumps(params)],
        stdin=null, stdout=slave, stderr=null)
    os.close(slave)
    null.close()
    pending, end = b'', time.time() + seconds
    try:
        while time.time() < end:
            if not select.select([master], [], [], 1)[0]:
                continue
            try:
                chunk = os.read(master, 4096)
            except OSError as error:
                if error.errno == errno.EIO:  # luna-send exited
                    return
                raise
            if not chunk:
                return
            pending += chunk
            while b'\n' in pending:
                line, pending = pending.split(b'\n', 1)
                if line.strip():
                    yield json.loads(line)
    finally:
        if proc.poll() is None:
            proc.terminate()
        proc.wait()
        os.close(master)


def pair(address):
    device = find_device(address)
    if device is None:
        sys.exit('%s is not in range. Put the pad in pairing mode and run scan again.' % address)
    if not device.get('paired'):
        # Some stacks refuse to page while an inquiry is running.
        call('/adapter/cancelDiscovery')
        print('Pairing with %s...' % (device.get('name') or address).encode('utf-8'))
        for reply in stream('/adapter/pair', {'address': address, 'subscribe': True}, 45):
            print('  ', json.dumps(reply))
            if reply.get('returnValue') is False:
                sys.exit('Pairing failed: %s' % reply.get('errorText'))
            # Only the device the user named gets here, so its passkey is accepted unseen.
            request = reply.get('request')
            if request == 'confirmPasskey':
                check(call('/adapter/supplyPasskeyConfirmation',
                           {'address': address, 'accept': True}), 'passkey confirmation')
            elif request == 'enterPinCode':
                check(call('/adapter/supplyPinCode', {'address': address, 'pin': '0000'}), 'PIN')
            elif request == 'endPairing':
                break
        device = find_device(address)
        if not (device and device.get('paired')):
            sys.exit('The TV did not report the pad as paired.')
        print('Paired.')
    connect(address)


def connect(address):
    status = call('/hid/getStatus', {'address': address})
    if not status.get('connected'):
        check(call('/hid/connect', {'address': address}, 30000), 'HID connection')
    for _ in range(10):
        if pads():
            break
        time.sleep(0.5)
    print('Connected.')
    show_pads()


def forget(address):
    call('/hid/disconnect', {'address': address})
    check(call('/adapter/unpair', {'address': address}), 'unpair')
    print('Forgotten.')


def pads():
    """(name, event node, id line) of every Bluetooth input device in the kernel."""
    found = []
    with open('/proc/bus/input/devices') as listing:
        for block in listing.read().split('\n\n'):
            if not block.startswith('I: Bus=0005'):
                continue
            name = re.search(r'N: Name="(.*)"', block)
            node = re.search(r'\bevent\d+', block)
            if node:
                found.append((name.group(1) if name else '?', '/dev/input/' + node.group(0),
                              block.split('\n')[0][3:]))
    return found


def show_pads():
    found = pads()
    if not found:
        print('No Bluetooth input device in the kernel yet.')
    for name, node, ident in found:
        print('%s  %s  [%s]' % (node, name, ident))


def status():
    for device in devices():
        if device.get('paired'):
            show(device)
    show_pads()


def test():
    found = pads()
    if not found:
        sys.exit('No Bluetooth input device. Pair or connect the pad first.')
    files = {}
    for name, node, _ in found:
        files[os.open(node, os.O_RDONLY | os.O_NONBLOCK)] = name
        print('Reading %s (%s)' % (node, name))
    try:
        while True:
            for fd in select.select(list(files), [], [])[0]:
                data = os.read(fd, EVENT.size * 64)
                for offset in range(0, len(data), EVENT.size):
                    _, _, etype, code, value = EVENT.unpack_from(data, offset)
                    if etype == EV_KEY:
                        print('button 0x%03x %s' % (code, 'down' if value else 'up'))
                    elif etype == EV_ABS:
                        print('axis   0x%02x  %d' % (code, value))
                sys.stdout.flush()
    except KeyboardInterrupt:
        pass


def main(args):
    plain = {'scan': scan, 'status': status, 'test': test}
    addressed = {'pair': pair, 'connect': connect, 'forget': forget}
    if len(args) == 1 and args[0] in plain:
        plain[args[0]]()
    elif len(args) == 2 and args[0] in addressed and MAC.match(args[1].lower()):
        addressed[args[0]](args[1].lower())
    else:
        sys.exit(__doc__)


if __name__ == '__main__':
    main(sys.argv[1:])
