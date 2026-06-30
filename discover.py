#!/usr/bin/env python3
"""One-off LAN discovery: find the LG TV (and any PS5) by SSDP + MAC vendor + hostname."""
import re, socket, subprocess, concurrent.futures, sys

# Partial OUI -> vendor map (uppercase, colon-less 6-hex prefixes).
LG_OUIS = {
    "00146C","001C62","001E75","001F6B","001FE3","002483","0025E5","0034DA",
    "003AAF","08D46A","0C651A","10683F","10F1F2","2021A5","34147B","344DF7",
    "388C50","3CBDD8","40B0FA","58A2B5","5CADCF","64995D","6CDDBC","7091F3",
    "88366C","9893CC","98D6F7","A816B2","A823FE","C4366C","C808E9","CC2D8C",
    "CCFA00","D013FD","DC0B34","E85B5B","E8F2E2","F80CF3",
}
SONY_OUIS = {  # Sony / Sony Interactive (PS4/PS5)
    "00D9D1","280DFC","709E29","78C881","80849C","C86314","FC0FE6","00041F",
    "001315","0019C5","001A80","001DBA","0024BE","00248D","0EB3C8","A8E3EE",
    "BC60A7","F8461C","00EB2D",
}

def local_ipv4s():
    out = subprocess.run(["ifconfig"], capture_output=True, text=True).stdout
    ips = re.findall(r"inet (\d+\.\d+\.\d+\.\d+) netmask", out)
    return [ip for ip in ips if not ip.startswith("127.")]

def ping(ip):
    subprocess.run(["ping", "-c1", "-W", "300", ip],
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

def sweep(subnet):
    targets = [f"{subnet}.{i}" for i in range(1, 255)]
    with concurrent.futures.ThreadPoolExecutor(max_workers=128) as ex:
        list(ex.map(ping, targets))

def arp_table():
    out = subprocess.run(["arp", "-a"], capture_output=True, text=True).stdout
    rows = []
    for line in out.splitlines():
        m = re.search(r"\(?(\d+\.\d+\.\d+\.\d+)\)?\s+at\s+([0-9a-fA-F:]+)", line)
        if not m:
            continue
        ip, mac = m.group(1), m.group(2)
        if mac.count(":") != 5 or "incomplete" in line:
            continue
        # normalise mac to 2-digit groups
        mac = ":".join(f"{int(p,16):02x}" for p in mac.split(":"))
        rows.append((ip, mac))
    return rows

def vendor(mac):
    oui = mac.replace(":", "").upper()[:6]
    if oui in LG_OUIS:  return "LG (TV?)"
    if oui in SONY_OUIS: return "Sony/PlayStation?"
    return ""

def hostname(ip):
    try:
        return socket.gethostbyaddr(ip)[0]
    except Exception:
        return ""

def ssdp_search(local_ips):
    msg = ("M-SEARCH * HTTP/1.1\r\nHOST: 239.255.255.250:1900\r\n"
           'MAN: "ssdp:discover"\r\nMX: 2\r\nST: ssdp:all\r\n\r\n').encode()
    found = {}
    for lip in local_ips:
        try:
            s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM, socket.IPPROTO_UDP)
            s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            s.setsockopt(socket.IPPROTO_IP, socket.IP_MULTICAST_TTL, 2)
            s.bind((lip, 0))
            s.settimeout(3)
            s.sendto(msg, ("239.255.255.250", 1900))
            while True:
                try:
                    data, addr = s.recvfrom(2048)
                except socket.timeout:
                    break
                found.setdefault(addr[0], b"")
                found[addr[0]] += data
            s.close()
        except Exception:
            pass
    return found

def main():
    lips = local_ipv4s()
    print(f"Local IPv4 interfaces: {lips}\n")
    subnets = sorted({ip.rsplit('.',1)[0] for ip in lips})
    for sn in subnets:
        print(f"Sweeping {sn}.0/24 ...", flush=True)
        sweep(sn)

    print("\nSSDP discovery (LG webOS announces here)...", flush=True)
    ssdp = ssdp_search(lips)
    lg_ssdp = {ip for ip, raw in ssdp.items()
               if re.search(rb"lg|webos", raw, re.I)}

    print("\n=== Discovered devices ===")
    print(f"{'IP':<16}{'MAC':<20}{'Guess':<20}{'Hostname'}")
    rows = arp_table()
    interesting = []
    for ip, mac in sorted(rows, key=lambda r: tuple(int(x) for x in r[0].split('.'))):
        guess = vendor(mac)
        if ip in lg_ssdp:
            guess = "LG webOS TV (SSDP!)"
        hn = hostname(ip)
        if guess or re.search(r"lg|webos|ps5|playstation|sony", hn, re.I):
            interesting.append((ip, mac, guess or "(by hostname)", hn))
        print(f"{ip:<16}{mac:<20}{guess:<20}{hn}")

    print("\n=== Likely TV / PS5 candidates ===")
    if interesting:
        for ip, mac, guess, hn in interesting:
            print(f"  {ip}   MAC {mac}   -> {guess}   {hn}")
    else:
        print("  None auto-identified. If the TV is ON, it should appear above —")
        print("  pick its row by elimination, or check your router's client list.")

if __name__ == "__main__":
    main()
