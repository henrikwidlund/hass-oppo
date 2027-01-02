# Oppo and Magnetar Home Assistant Integration

A custom Home Assistant integration for controlling Blu-Ray players via their TCP/IP control protocol. Supported models: BDP-83, BDP-93/95, BDP-103/105 and UDP-203/205. Magnetar players are also supported (see [Magnetar players](#magnetar-players)).

## Features

- **Power control**: Turn on/off
- **Playback control**: Play, pause, stop, next/previous track
- **Volume control**: Volume up/down, set level, mute
- **Input source selection**: Switch between model-specific inputs (see [Supported Input Sources](#supported-input-sources))
- **Repeat and shuffle**: Set repeat mode (off/one/all) and toggle shuffle
- **Media info**: Track name, album, artist, playback position/duration
- **Extended state attributes**: Disc type, audio type, subtitle type, aspect ratio, 3D status, HDR status, video resolution
- **Real-time updates**: Oppo/pre-20X players stream detailed status via verbose mode 3; Magnetar players stream real state via a separate push channel (see [Magnetar players](#magnetar-players))
- **Auto-discovery**: UDP-203/205 and BDP-103/105 are found automatically on your network. BDP-83, BDP-93/95 and Magnetar players are found automatically only after one player is set up (see [Auto-discovery](#auto-discovery))
- **Custom services**: Dimmer, Pure Audio toggle, on-screen info toggle, audio language cycle, subtitle cycle, zoom cycle, eject, fast forward, fast reverse, power toggle (see [Services](#services))
- **Automatic reconnection**: Reconnects automatically if the connection is lost

## Installation

### HACS (Recommended)

[![Open your Home Assistant instance and open a repository inside the Home Assistant Community Store.](https://my.home-assistant.io/badges/hacs_repository.svg)](https://my.home-assistant.io/redirect/hacs_repository/?owner=henrikwidlund&repository=hass-oppo&category=Integration)

1. Install [HACS](https://hacs.xyz/) if you don't already have it.
2. Home Assistant → HACS → Integrations.
3. Search “Oppo/Magnetar Blu-ray Players” → Install.
4. Restart Home Assistant.

### Manual Installation
1. Clone or download this repository.
2. Copy `custom_components/oppo_udp` into your HA `custom_components/` directory.
3. Restart HA.

Manual installs won’t auto-notify updates-watch the repo if you go this route.

## Configuration

1. Go to **Settings** → **Devices & Services** → **Add Integration**
2. Search for "Oppo/Magnetar Blu-ray Players"
3. Enter the IP address of your player
4. Enter the TCP port (default is 23)
5. Enter a name for the entity (default is "Oppo UDP-203")
6. Select your model (BDP-83, BDP-93/95, BDP-103/105, UDP-203, UDP-205 or Magnetar)
7. Leave the port at the default and the correct port for the selected model is applied automatically (BDP-83: 19999; BDP-93/95/103/105: 48360; UDP-203/205: 23; Magnetar: 8102), or set it explicitly to override.
8. For Magnetar players, enter the player's MAC address (required, used to wake it on power on).

### Change the address of a player

To change the host, the port or the MAC address (Magnetar only) of a player, go to **Settings** → **Devices & Services**, open the integration and select **Reconfigure** in the menu of the player. When the host or the port changes, the player must be reachable at the new address, or the change is not saved. For a BDP model or a Magnetar player, port 23 is saved as the port of that model. The name and the model cannot be changed there.

### Auto-discovery

A player that is found automatically shows up under **Settings** → **Devices & Services** for you to confirm and add. Which players are found depends on whether a player of this integration is already set up:

- **Always**: UDP-203/205 and BDP-103/103D/105/105D are found via UPnP/SSDP (the same mechanism used for DLNA).
- **Only after one player is set up**: BDP-83, BDP-93/95 and Magnetar players. Home Assistant starts the two probes below only when it sets up a player of this integration, so add the first one of these players manually with the steps above. The probes then run at each start of Home Assistant and every 10 minutes.
  - All Oppo models (BDP-83/93/95/103/105 and UDP-203/205) are found via a legacy UDP discovery probe - undocumented by Oppo, reverse-engineered from their now-discontinued mobile app.
  - Magnetar players are found via an SSDP-style UDP probe, reverse-engineered from the Magnetar mobile app (Magnetar's own manual doesn't document discovery at all).

None of the non-SSDP mechanisms are officially documented, so if a player doesn't show up, add it manually with the steps above and check that your network allows UDP broadcast/multicast traffic to and from your Home Assistant host.

### Magnetar players

Magnetar players mostly speak a fire-and-forget network-control protocol on TCP port 8102: most commands are acknowledged with `ack` and carry no state. Right after connecting, the integration also sends an identify command - undocumented by the official manual, that makes the player start pushing its real power/playback/volume/now-playing state on the same connection. As a result:

- State is **real**, not assumed, once that push connection is up - it reflects what the player is actually doing, including changes made outside Home Assistant (IR remote, front panel). Until the push channel connects (e.g. right after a Home Assistant restart, or while the player is unreachable), state falls back to **optimistic** (assumed) - derived from the last command the integration sent - and the entity is flagged `assumed_state` for that window; the last assumed state is restored across Home Assistant restarts.
- Once the push channel is up, media info (track/artist/album, position/duration) and extended state attributes (HDR, 4K, color space, deep color, frame rate, channel, frequency, media type, repeat mode) are available, read-only.
- Supported features: power on/off, play, pause, stop, next/previous, volume up/down, mute, plus the custom services below.
- Not available (no protocol support for setting them): input source selection, set-volume-to-level, repeat/shuffle.
- A MAC address is required. Power on sends a Wake-on-LAN magic packet before the power command as the players go into sleep mode after being powered off for some time.

### Older Oppo players (BDP-83/93/95/103/105)

These players share the Oppo command codes but use the IP `REMOTE <CODE>` framing on model-specific ports (BDP-83: 19999; BDP-93/95/103/105: 48360). On most firmware, power, playback, volume (up/down/set/mute), repeat/shuffle and real-time streaming updates all work the same as on the UDP-20X. Some newer capabilities are not present in the older protocol:

- **BDP-83 / BDP-93/95**: no input-source selection.
- **BDP-103/105**: input-source selection is supported (see below).
- **Firmware that ignores set commands**: some firmware (for example BDP-105 `10XEU-83-1226`) gives no reply to set commands with a parameter (`SVM`, `SVL`, `SIS`) over the network, so it also sends no status updates. On all pre-20X players the integration polls the state every 5 seconds until the first status update arrives. While it polls, it also reads the state right after a power-on from turn on or power toggle. When the player does not answer `SVL` or `SIS`, the integration:
  - sets the volume with `VUP`/`VDN` steps. The service call fails with an error while muted, if the player is not on, if the volume level cannot be read or if the player does not accept a key;
  - selects the input source (BDP-103/105) with the remote keys `SRC` (input menu), `NDN`/`NUP` and `SEL`. This stops playback. The service call fails with an error if the player is not on, if the player does not accept a key or if the current input cannot be read.
- **All pre-20X**: no aspect-ratio, 3D or HDR (the players don't expose those queries). Track name/album/artist is available for these players too, but via a separate HTTP JSON API on port 436 rather than the telnet protocol (see [Protocol](#protocol)) - confirmed on BDP-103/105; BDP-83/93/95 support is untested but expected to work the same way, and fails silently (metadata just stays empty) if it doesn't.

## Requirements

- Oppo BDP-83 / BDP-93/95 / BDP-103/105 / UDP-203 / UDP-205, or Magnetar player
- Player must be connected to your network
- The player communicates on TCP port 23 (UDP-20X), 19999 (BDP-83), 48360 (BDP-93/95/103/105) or 8102 (Magnetar); pre-20X players additionally use port 436 for track metadata
- If you want to power the player on via the integration, enable network in standby in the player's settings
- Home Assistant `2026.10.0` or newer
- Python `3.14.2` or newer (matches Home Assistant's bundled Python)

## Protocol

This integration communicates with the player using the Oppo RS-232 and IP Control Protocol. UDP-20X players use `#CMD\r` framing on port 23; pre-20X players (BDP-83/93/95/103/105) use the IP `REMOTE CMD` framing on their model-specific ports. In both cases responses are received as `@OK value\r` or `@ER error\r`.

The integration enables verbose mode 3 (detailed unsolicited status updates) so the player pushes state changes - including playback progress - in real-time without polling. Pre-20X players are polled until the first status update arrives (see [Older Oppo players](#older-oppo-players-bdp-839395103105)).

Pre-20X players additionally expose track name/album/artist via a separate, proprietary HTTP JSON API on port 436 (undocumented by Oppo, reverse-engineered from their BDP-10x MediaControl mobile app). The integration queries it whenever the telnet status updates indicate track/disc info may have changed, and on polls during audio playback while a player sends no status updates. After three queries in a row with no HTTP reply, the integration skips this query for 10 minutes or until it reconnects to the player.

Magnetar players use a different, undocumented protocol on port 8102 instead (see [Magnetar players](#magnetar-players)).

## Cover art and internet services

For music, the integration looks up the album cover on the internet. This sends the names of what you play to a public service. There is no option to turn this off.

- **What is sent**: the artist name and the album name go to `musicbrainz.org` as a search. When the player reports no album, the artist name and the track name are sent. For a Magnetar player, the track name is the file name when an audio file has no title. Each request has a User-Agent header with the name, the version and the repository URL of this integration. For up to five of the best matches, the integration then asks `coverartarchive.org` if a front cover exists. These requests hold the MusicBrainz release ID and the same User-Agent header, and no names. `coverartarchive.org` can redirect such a request to another server, and the integration follows the redirect.
- **When**: only when the player reports an artist and an album or track name. For Oppo players, also only when the disc type is CD, HDCD, SACD or DVD-Audio. For Magnetar players, also only when the media type is `cd`, `sacd` or `audio`. A lookup runs when the artist or the album changes. When there is no album, it runs when the artist or the track changes. Nothing is sent for movies.
- **Cache and rate limit**: results are kept in memory for 3 hours, or for 5 minutes after a failed request, so the same album is not looked up again in that time. The cache holds up to 256 lookups. All players together send at most one request per second to `musicbrainz.org`.
- **The image**: the integration does not download the image. It sets the entity picture to a `coverartarchive.org` URL. The browser or app that shows the player loads the image from that URL, or asks Home Assistant to load it.

## Supported Input Sources

### BDP-103/105
- Blu-Ray Player
- HDMI Front
- HDMI Back
- ARC HDMI Out 1
- ARC HDMI Out 2
- Optical
- Coaxial
- USB Audio

_Optical, Coaxial and USB Audio are BDP-105 only._

### UDP-203
- Blu-Ray Player
- HDMI In
- ARC HDMI Out

### UDP-205
- Blu-Ray Player
- HDMI In
- Optical
- Coaxial
- USB Audio

_BDP-83 and BDP-93/95 have no input-source control._

## Services

The integration exposes the following services. All take an entity target.

| Service                          | Description                                               |
|----------------------------------|-----------------------------------------------------------|
| `oppo_udp.dimmer`                | Cycle the front-panel display brightness (On / Dim / Off) |
| `oppo_udp.pure_audio_toggle`     | Toggle Pure Audio mode (disables video output)            |
| `oppo_udp.info_toggle`           | Show or hide the on-screen display                        |
| `oppo_udp.audio_language_toggle` | Cycle to the next audio language or channel               |
| `oppo_udp.subtitle_toggle`       | Cycle to the next subtitle language                       |
| `oppo_udp.zoom`                  | Cycle zoom / aspect-ratio mode                            |
| `oppo_udp.eject`                 | Toggle the disc tray open or closed                       |
| `oppo_udp.fast_forward`          | Fast forward (cycles through the fast-forward speeds)     |
| `oppo_udp.fast_reverse`          | Fast reverse (cycles through the rewind speeds)           |
| `oppo_udp.power_toggle`          | Toggle the player between on and standby                  |

Example:

```yaml
service: oppo_udp.pure_audio_toggle
target:
  entity_id: media_player.oppo_udp_203
```

## Known Issues

- **Player becomes unresponsive to IP commands**: The Oppo UDP-20X players have a known issue where they can become completely unresponsive to IP control commands. IR and front panel controls still work in this state. To restore IP control, you need to physically disconnect the power cable, then power the player back on (the network stack only starts when the player is powered on).
- **Single connection limit**: The player only supports one TCP connection at a time. If you need multiple systems to control the player simultaneously, use [oppo-multiplexer](https://github.com/henrikwidlund/oppo-multiplexer) to broker the connections.
- **Input source switching after power on**: The player may accept a power on command and report success while still transitioning between states. If you want to switch input source immediately after powering on, add a delay of a few seconds to allow the player to fully start.
- **Track metadata accuracy**: The artist, album, and track name information may not always be available or accurate. This is a limitation of what the player provides.

## Troubleshooting

- **Cannot connect**: Ensure the player is powered on and on the same network. Check that no other application is connected to port 23 (only one TCP connection is allowed at a time).
- **Slow responses**: The integration rate-limits commands to 100ms intervals to avoid overwhelming the player.
- **State not updating**: If the player loses connection, it will automatically attempt to reconnect every 30 seconds.
- **Magnetar playback status stuck on one value**: The player's `<state>` field (play/pause/stop) isn't documented anywhere and was inferred rather than confirmed against real hardware. If your firmware reports something else, playback status won't update (power, volume and media info still will) - check the Home Assistant log for "Unrecognized Magnetar playback state" and open an issue with the logged value.
- **Player not found by auto-discovery**: Several of the discovery mechanisms rely on UDP broadcast/multicast reaching your Home Assistant host - check your router/firewall allows that traffic, then add the player manually (see [Configuration](#configuration)). BDP-83, BDP-93/95 and Magnetar players are found only after one player is set up (see [Auto-discovery](#auto-discovery)).
- **No track/album/artist on a pre-20X player**: This is fetched over HTTP from port 436, confirmed only on BDP-103/105. If your player doesn't expose that API, this will silently stay empty - check the Home Assistant log for "Failed to query http://.../getmusicplayinfo".
